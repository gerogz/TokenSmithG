import argparse
import json
import pathlib
import re
import sys
import numpy as np
from typing import Dict, Optional

from src.config import QueryPlanConfig
from src.generator import answer
from src.index_builder import build_index
from src.instrumentation.logging import init_logger, get_logger, RunLogger
from src.ranking.ranker import EnsembleRanker
from src.preprocessing.chunking import DocumentChunker
from src.retriever import apply_seg_filter, BM25Retriever, FAISSRetriever, load_artifacts
from src.embedder import SentenceTransformer
from src.query_enhancement import generate_hypothetical_document


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the application."""
    parser = argparse.ArgumentParser(
        description="Welcome to TokenSmith!"
    )

    # Required arguments
    parser.add_argument(
        "mode",
        choices=["index", "chat"],
        help="operation mode: 'index' to build index, 'chat' to query"
    )

    # Common arguments
    parser.add_argument(
        "--pdf_dir",
        default="data/chapters/",
        help="directory containing PDF files (default: %(default)s)"
    )
    parser.add_argument(
        "--index_prefix",
        default="textbook_index",
        help="prefix for generated index files (default: %(default)s)"
    )
    parser.add_argument(
        "--model_path",
        help="path to generation model (uses config default if not specified)"
    )
    parser.add_argument(
        "--system_prompt_mode",
        choices=["baseline", "tutor", "concise", "detailed"],
        default="baseline",
        help="system prompt mode (choices: baseline, tutor, concise, detailed)"
    )
    
    # Indexing-specific arguments
    indexing_group = parser.add_argument_group("indexing options")
    indexing_group.add_argument(
        "--pdf_range",
        metavar="START-END",
        help="specific range of PDFs to index (e.g., '27-33')"
    )
    indexing_group.add_argument(
        "--keep_tables",
        action="store_true",
        help="include tables in the index"
    )
    indexing_group.add_argument(
        "--visualize",
        action="store_true",
        help="generate visualizations during indexing"
    )

    return parser.parse_args()


def run_index_mode(args: argparse.Namespace, cfg: QueryPlanConfig):
    """Handles the logic for building the index."""

    # Robust range filtering
    try:
        if args.pdf_range:
            start, end = map(int, args.pdf_range.split("-"))
            pdf_paths = [f"{i}.pdf" for i in range(start, end + 1)] # Inclusive range
            print(f"Indexing PDFs in range: {start}-{end}")
        else:
            pdf_paths = None
    except ValueError:
        print(f"ERROR: Invalid format for --pdf_range. Expected 'start-end', but got '{args.pdf_range}'.")
        sys.exit(1)
    
    strategy = cfg.make_strategy()
    chunker = DocumentChunker(strategy=strategy, keep_tables=args.keep_tables)
    
    artifacts_dir = cfg.make_artifacts_directory()

    build_index(
        markdown_file="data/book_with_pages.md",
        chunker=chunker,
        chunk_config=cfg.chunk_config,
        embedding_model_path=cfg.embed_model,
        artifacts_dir=artifacts_dir,
        index_prefix=args.index_prefix,
        do_visualize=args.visualize,
    )

def use_indexed_chunks(question: str, chunks: list, logger: "RunLogger") -> list:
    """
    Retrieve chunks from extracted_sections.json based on keyword matching.
    Uses extracted_sections.json directly instead of page-to-chunk mapping.
    Prioritizes technical terms and avoids summary sections when better matches exist.
    """
    with open('data/extracted_sections.json', 'r') as f:
        sections = json.load(f)

    keywords = get_keywords(question)
    
    ranked_chunks = []
    keyword_lower = [k.lower() for k in keywords]
    
    # Separate compound terms (technical terms) from individual keywords
    # Compound terms are typically the first few from get_keywords
    # Assume first 3-5 keywords are likely compound terms if they contain hyphens or special chars
    compound_keywords = [kw for kw in keyword_lower if '-' in kw or '+' in kw or len(kw.split()) > 1]
    individual_keywords = [kw for kw in keyword_lower if kw not in compound_keywords]
    
    # Search sections for matching keywords
    matching_sections = []
    for section in sections:
        content_lower = section.get('content', '').lower()
        heading_lower = section.get('heading', '').lower()
        heading = section.get('heading', '').lower()
        
        # Skip summary sections if we have better matches (but keep them as fallback)
        is_summary = 'summary' in heading
        
        # Weight compound terms higher (3x weight) and matches in heading higher (2x weight)
        score = 0
        
        # Check compound terms first (higher weight)
        for kw in compound_keywords:
            if kw in content_lower:
                score += 3
            if kw in heading_lower:
                score += 6  # Compound term in heading is very strong
        
        # Check individual keywords (normal weight)
        for kw in individual_keywords:
            if kw in content_lower:
                score += 1
            if kw in heading_lower:
                score += 2  # Keyword in heading is stronger
        
        # Penalize summary sections slightly (-1 point) so non-summary sections are preferred
        if is_summary:
            score -= 1
        
        if score > 0:
            matching_sections.append((score, section, is_summary))
    
    # Sort by score (descending), with non-summary sections preferred when scores are equal
    matching_sections.sort(key=lambda x: (x[0], not x[2]), reverse=True)
    
    # Extract content from top matching sections
    for score, section, _ in matching_sections[:5]:  # Top 5 sections
        content = section.get('content', '').strip()
        if content:
            ranked_chunks.append(content)
    
    return ranked_chunks

def get_answer(
    question: str,
    cfg: QueryPlanConfig,
    args: argparse.Namespace,
    logger: "RunLogger",
    artifacts: Optional[Dict] = None,
    golden_chunks: Optional[list] = None,
    is_test_mode: bool = False
) -> str:
    """
    Run a single query through the pipeline.
    """    
    chunks = artifacts["chunks"]
    sources = artifacts["sources"]
    retrievers = artifacts["retrievers"]
    ranker = artifacts["ranker"]
    
    logger.log_query_start(question)
    
    # Step 1: Get chunks (golden, retrieved, or none)
    chunks_info = None
    hyde_query = None
    if golden_chunks and cfg.use_golden_chunks:
        # Use provided golden chunks
        ranked_chunks = golden_chunks
    elif cfg.disable_chunks:
        # No chunks - baseline mode
        ranked_chunks = []
    elif cfg.use_indexed_chunks:
        # Use chunks from the textbook index
        ranked_chunks = use_indexed_chunks(question, chunks, logger)
    else:
        # Step 0: Query Enhancement (HyDE if enabled)
        retrieval_query = question
        hyde_query = None
        
        if cfg.use_hyde:
            model_path = args.model_path or cfg.model_path
            hypothetical_doc = generate_hypothetical_document(
                question, model_path, max_tokens=cfg.hyde_max_tokens
            )
            retrieval_query = hypothetical_doc
            hyde_query = hypothetical_doc
        
        # Step 1: Retrieval
        pool_n = max(cfg.pool_size, cfg.top_k + 10)
        raw_scores: Dict[str, Dict[int, float]] = {}
        
        for retriever in retrievers:
            raw_scores[retriever.name] = retriever.get_scores(retrieval_query, pool_n, chunks)
        # Step 2: Ranking
        ordered = ranker.rank(raw_scores=raw_scores)
        topk_idxs = apply_seg_filter(cfg, chunks, ordered)
        logger.log_chunks_used(topk_idxs, chunks, sources)
        
        ranked_chunks = [chunks[i] for i in topk_idxs]
        
        # Step 3: Relevance filtering (hallucination prevention) - for FAISS/BM25 only
        if cfg.relevance_threshold > 0.0 and ranked_chunks:
            # Compute similarity between query and top chunk
            embedder = artifacts.get("embedder")
            if embedder is None:
                # Initialize embedder if not in artifacts
                embedder = SentenceTransformer(cfg.embed_model)
                artifacts["embedder"] = embedder
            
            # Normalize embeddings for cosine similarity
            query_embedding = embedder.encode([question], normalize=True)[0]
            top_chunk_embedding = embedder.encode([ranked_chunks[0]], normalize=True)[0]
            similarity = float(np.dot(query_embedding, top_chunk_embedding))
            
            if similarity < cfg.relevance_threshold:
                return "Not found in textbook."
            
    # If no chunks were retrieved and we're not in baseline mode, return "Not found"
    if not cfg.disable_chunks and not ranked_chunks:
        return "Not found in textbook."
    
    # Step 4: Capture chunk info if in test mode
    if is_test_mode and not cfg.use_indexed_chunks:
        # Compute individual ranker ranks (only for FAISS/BM25 path)
        faiss_scores = raw_scores.get("faiss", {})
        bm25_scores = raw_scores.get("bm25", {})
        
        faiss_ranked = sorted(faiss_scores.keys(), key=lambda i: faiss_scores[i], reverse=True)  # Higher score = better
        bm25_ranked = sorted(bm25_scores.keys(), key=lambda i: bm25_scores[i], reverse=True)  # Higher score = better
        
        faiss_ranks = {idx: rank + 1 for rank, idx in enumerate(faiss_ranked)}
        bm25_ranks = {idx: rank + 1 for rank, idx in enumerate(bm25_ranked)}
        
        chunks_info = []
        for rank, idx in enumerate(topk_idxs, 1):
            chunks_info.append({
                "rank": rank,
                "chunk_id": idx,
                "content": chunks[idx],
                "faiss_score": faiss_scores.get(idx, 0),
                "faiss_rank": faiss_ranks.get(idx, 0),
                "bm25_score": bm25_scores.get(idx, 0),
                "bm25_rank": bm25_ranks.get(idx, 0),
            })
    elif is_test_mode and cfg.use_indexed_chunks:
        # For indexed chunks, just record the chunk content
        chunks_info = []
        for rank, chunk in enumerate(ranked_chunks, 1):
            chunks_info.append({
                "rank": rank,
                "chunk_id": rank - 1,  # Use rank as ID for indexed chunks
                "content": chunk,
            })
    
    # Step 5: Generation
    model_path = args.model_path or cfg.model_path
    system_prompt = args.system_prompt_mode or cfg.system_prompt_mode
    ans = answer(
        question, 
        ranked_chunks, 
        model_path, 
        max_tokens=cfg.max_gen_tokens, 
        system_prompt_mode=system_prompt
    )
    
    if is_test_mode:
        return ans, chunks_info, hyde_query
    return ans

def get_keywords(question: str) -> list:
    """
    Extract keywords from the question, prioritizing technical terms.
    Uses general heuristics to identify technical terms (acronyms, hyphenated terms, 
    multi-word phrases) rather than hardcoding specific terms.
    """
    # Expanded stopwords - include common verbs, question words, and generic terms
    stopwords = set([
        "the", "is", "at", "which", "on", "for", "a", "an", "and", "or", "in", 
        "to", "of", "by", "with", "that", "this", "it", "as", "are", "was", "what",
        "how", "does", "do", "use", "uses", "used", "using", "ensure", "ensures", 
        "show", "shows", "tell", "tells", "explain", "explains", "describe", "describes",
        "what", "where", "when", "why", "who", "can", "could", "should", "would",
        "me", "you", "him", "her", "them", "us", "about", "during", "happens", "happen",
        "work", "works", "worked", "make", "makes", "made", "get", "gets", "got",
        "has", "have", "had", "will", "was", "were", "be", "been", "being"
    ])
    
    compound_terms = []
    
    # 1. Extract hyphenated terms (technical compound words)
    # e.g., "fan-out", "write-ahead", "disk-based"
    hyphenated = re.findall(r'\b[a-z]+(?:[+\-]?[a-z0-9]+)+\b', question.lower())
    compound_terms.extend(hyphenated)
    
    # 2. Extract acronyms (all caps words, or mixed case with numbers/special chars)
    # e.g., "ARIES", "SQL", "BCNF", "3NF", "B+", "OLTP"
    acronyms = re.findall(r'\b[A-Z]{2,}\b|\b[A-Z][0-9+\-]+\b|\b[0-9]+[A-Z]+\b', question)
    compound_terms.extend([a.lower() for a in acronyms])
    
    # 3. Extract multi-word technical phrases (noun phrases)
    # Look for sequences of capitalized words (potential proper nouns/technical terms)
    # e.g., "B+ tree", "Write-Ahead Log", "Recovery Manager"
    capitalized_phrases = re.findall(r'\b(?:[A-Z][a-z]+(?:[+\-][a-z]+)?\s+)+[A-Z]?[a-z]+\b', question)
    # Also catch phrases with special chars: "B+ tree", "write-ahead log"
    special_char_phrases = re.findall(r'\b[a-z]+[+\-][a-z]+\s+[a-z]+\b', question.lower())
    compound_terms.extend([p.lower().strip() for p in capitalized_phrases + special_char_phrases])
    
    # 4. Extract noun + noun combinations (common technical term pattern)
    # Look for sequences like "tree index", "recovery manager", "log record"
    # This catches terms that might not be capitalized
    noun_phrases = []
    words = question.lower().split()
    # Skip first 1-2 words if they're question words (e.g., "How does", "What is", "Tell me")
    start_idx = 0
    question_starters = {'how', 'what', 'tell', 'explain', 'describe', 'show'}
    if len(words) > 1 and words[0] in question_starters:
        start_idx = 1 if words[1] in stopwords or len(words[1]) <= 2 else 2
    
    for i in range(start_idx, len(words) - 1):
        w1 = re.sub(r'[^\w]', '', words[i])
        w2 = re.sub(r'[^\w]', '', words[i + 1])
        # Both must be non-stopwords and meaningful (> 3 chars)
        if (w1 not in stopwords and w2 not in stopwords and 
            len(w1) > 3 and len(w2) > 3):  # Require both > 3 chars (more selective)
            noun_phrases.append(f"{w1} {w2}")
    
    compound_terms.extend(noun_phrases)
    
    # Normalize and deduplicate compound terms
    normalized_compounds = []
    for term in compound_terms:
        # Normalize: strip, lowercase, normalize spaces/hyphens
        normalized = re.sub(r'\s+', ' ', term.strip().lower())
        normalized = re.sub(r'[^\w\s+\-]', '', normalized)  # Remove punctuation
        if len(normalized) > 2:  # Keep meaningful terms
            normalized_compounds.append(normalized)
    
    compound_terms = list(dict.fromkeys(normalized_compounds))  # Remove duplicates
    
    # Remove compound terms from question to avoid double-counting
    question_clean = question
    for term in compound_terms:
        # Remove with variations (spaces, hyphens, etc.)
        term_variations = [
            term,
            term.replace('-', ' '),
            term.replace(' ', '-'),
            term.replace('-', ''),
        ]
        for variant in term_variations:
            question_clean = re.sub(re.escape(variant), '', question_clean, flags=re.IGNORECASE)
    
    # Extract individual words (excluding stopwords and already extracted compounds)
    words = re.findall(r'\b\w+\b', question_clean.lower())
    # Filter: remove stopwords, keep words > 3 chars (more selective for technical terms)
    keywords = [word.strip('.,!?()[]') for word in words 
                if word.strip('.,!?()[]') not in stopwords and len(word.strip('.,!?()[]')) > 3]
    
    # Sort individual keywords by length (longer = more likely to be technical)
    keywords.sort(key=len, reverse=True)
    
    # Filter out any compound terms that are actually stopword combinations
    # (e.g., "how does", "tell me", "what is", "explain natural")
    stopword_phrases = {'how does', 'tell me', 'what is', 'what are', 'how do', 'explain', 'describe'}
    filtered_compounds = []
    for ct in compound_terms:
        words_in_term = ct.split()
        # Skip if it's a known stopword phrase or if all words are stopwords
        if (ct not in stopword_phrases and 
            not all(word in stopwords for word in words_in_term) and
            # Skip if it starts with a stopword (e.g., "explain natural")
            (not words_in_term or words_in_term[0] not in stopwords)):
            filtered_compounds.append(ct)
    compound_terms = filtered_compounds
    
    # Combine: compound terms first (higher priority), then individual keywords
    all_keywords = compound_terms + keywords
    
    # Remove duplicates while preserving order
    seen = set()
    result = []
    for kw in all_keywords:
        if kw not in seen:
            seen.add(kw)
            result.append(kw)
    
    return result

def run_chat_session(args: argparse.Namespace, cfg: QueryPlanConfig):
    """
    Initializes artifacts and runs the main interactive chat loop.
    """
    logger = get_logger()
    # planner = HeuristicQueryPlanner(cfg)

    # Load artifacts, initialize retrievers and rankers once before the loop.
    print("Welcome to Tokensmith! Initializing chat...")
    try:
        # Disabled till we fix the core pipeline
        # cfg = planner.plan(q)
        artifacts_dir = cfg.make_artifacts_directory()
        faiss_index, bm25_index, chunks, sources = load_artifacts(
            artifacts_dir=artifacts_dir, 
            index_prefix=args.index_prefix
        )

        retrievers = [
            FAISSRetriever(faiss_index, cfg.embed_model),
            BM25Retriever(bm25_index)
        ]
        ranker = EnsembleRanker(
            ensemble_method=cfg.ensemble_method,
            weights=cfg.ranker_weights,
            rrf_k=int(cfg.rrf_k)
        )
        
        # Package artifacts for reuse
        artifacts = {
            "chunks": chunks,
            "sources": sources,
            "retrievers": retrievers,
            "ranker": ranker
        }
    except Exception as e:
        print(f"ERROR: Failed to initialize chat artifacts: {e}")
        print("Please ensure you have run 'index' mode first.")
        sys.exit(1)

    print("Initialization complete. You can start asking questions!")
    print("Type 'exit' or 'quit' to end the session.")
    while True:
        try:
            q = input("\nAsk > ").strip()
            if not q:
                continue
            if q.lower() in {"exit", "quit"}:
                print("Goodbye!")
                break

            # Use the single query function
            ans = get_answer(q, cfg, args, logger=logger,artifacts=artifacts)

            print("\n=================== START OF ANSWER ===================")
            print(ans.strip() if ans and ans.strip() else "(No output from model)")
            print("\n==================== END OF ANSWER ====================")
            logger.log_generation(ans, {"max_tokens": cfg.max_gen_tokens, "model_path": args.model_path or cfg.model_path})

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\nAn unexpected error occurred: {e}")
            logger.log_error(str(e))
            break

    # TODO: Fix completion logging.
    # logger.log_query_complete()


def main():
    """Main entry point for the script."""
    args = parse_args()

    # Config loading
    config_path = pathlib.Path("config/config.yaml")
    cfg = None
    if config_path.exists():
        cfg = QueryPlanConfig.from_yaml(config_path)

    if cfg is None:
        raise FileNotFoundError(
            "No config file provided and no fallback found at config/ or ~/.config/tokensmith/"
        )

    init_logger(cfg)

    if args.mode == "index":
        run_index_mode(args, cfg)
    elif args.mode == "chat":
        run_chat_session(args, cfg)


if __name__ == "__main__":
    main()
