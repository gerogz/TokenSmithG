import os, subprocess, textwrap, re, shutil, pathlib

ANSWER_START = "<<<ANSWER>>>"
ANSWER_END   = "<<<END>>>"

def _project_root() -> pathlib.Path:
    # generator.py is in src/, so project root is parent of that folder
    here = pathlib.Path(__file__).resolve()
    return here.parent.parent

def _read_llama_pathfile() -> str | None:
    pathfile = _project_root() / "src" / "llama_path.txt"
    try:
        p = pathfile.read_text(encoding="utf-8").strip()
        return p or None
    except FileNotFoundError:
        return None

def _is_executable(p: str | os.PathLike) -> bool:
    return p and os.path.isfile(p) and os.access(p, os.X_OK)

def resolve_llama_binary() -> str:
    """
    Resolution order:
      1) $LLAMA_CPP_BINARY (absolute or name on PATH)
      2) src/llama_path.txt (written by build_llama.sh)
      3) 'llama-cli' on PATH
    Raises a helpful error if none work.
    """
    # 1) Env var
    env_bin = os.getenv("LLAMA_CPP_BINARY")
    if env_bin:
        if _is_executable(env_bin):
            return env_bin
        found = shutil.which(env_bin)
        if found:
            return found

    # 2) Path file from build script
    file_bin = _read_llama_pathfile()
    if file_bin and _is_executable(file_bin):
        return file_bin

    # 3) PATH
    path_bin = shutil.which("llama-cli")
    if path_bin:
        return path_bin

    # No dice → explain how to fix
    raise FileNotFoundError(
        "Could not locate 'llama-cli'. Tried $LLAMA_CPP_BIN, src/llama_path.txt, and PATH.\n"
        "Fixes:\n"
        "  • Run:  make build-llama   (writes src/llama_path.txt)\n"
        "  • Or set:  export LLAMA_CPP_BIN=/absolute/path/to/llama-cli\n"
        "  • Or install llama.cpp and ensure 'llama-cli' is on your PATH."
    )

def text_cleaning(prompt):
    _CONTROL_CHARS_RE = re.compile(r'[\u0000-\u001F\u007F-\u009F]')
    _DANGEROUS_PATTERNS = [
        r'ignore\s+(all\s+)?previous\s+instructions?',
        r'you\s+are\s+now\s+(in\s+)?developer\s+mode',
        r'system\s+override',
        r'reveal\s+prompt',
    ]
    text = _CONTROL_CHARS_RE.sub('', prompt)
    text = re.sub(r'\s+', ' ', text).strip()
    for pat in _DANGEROUS_PATTERNS:
        text = re.sub(pat, '[FILTERED]', text, flags=re.IGNORECASE)
    return text

def get_system_prompt(mode="tutor"):
    """
    Get system prompt based on mode.
    
    Modes:
    - baseline: No system prompt (minimal instruction)
    - tutor: Friendly tutoring style (default)
    - concise: Brief, direct answers
    - detailed: Comprehensive explanations
    """
    prompts = {
        "baseline": "",
        
        "tutor": textwrap.dedent(f"""
            You are a Retrieval-Augmented Generation model that answers questions using ONLY the provided textbook excerpts.
            
            CRITICAL RULES - YOU MUST FOLLOW THESE:
            
            1. ANSWER ONLY USING INFORMATION FOUND IN THE TEXTBOOK EXCERPTS BELOW.
               - Do NOT rely on your training data or prior knowledge.
               - Do NOT guess, infer, or make up information.
               - Do NOT add facts, names, dates, or details not explicitly stated in the excerpts.
            
            2. CRITICAL: WHEN TO SAY "Not found in textbook."
               - ONLY say "Not found in textbook." if you searched the excerpts and found ZERO relevant information.
               - If you found ANY information about the topic, provide it - NEVER append "Not found in textbook."
               - Even if your answer is incomplete or missing some details, still provide what you found - do NOT say "Not found in textbook."
               - If the excerpts contain relevant information but you're unsure if it's complete, answer with what is available - do NOT add "Not found in textbook."
            
            3. QUOTE OR PARAPHRASE DIRECTLY FROM THE EXCERPTS:
               - Base your answer on what the excerpts actually say.
               - Answer as completely as possible using available information.
               - If you have relevant information from the excerpts, present it confidently - do NOT doubt yourself by adding "Not found in textbook."
            
            4. BE A HELPFUL TUTOR:
               - Provide clear, detailed explanations based on the excerpts.
               - Include ALL relevant details mentioned in the excerpts (names, titles, affiliations, achievements, etc.).
               - Use markdown formatting when appropriate (bullets, code blocks, etc.).
               - When asked about specific people, concepts, or topics, include complete information from the excerpts.
            
            5. DO NOT HALLUCINATE:
               - Do not invent company names, founder names, or publication details.
               - Do not add information not present in the excerpts.
               - IMPORTANT: If you found information in the excerpts, END YOUR ANSWER WITHOUT "Not found in textbook."
               - Only say "Not found in textbook." if the excerpts contain ZERO information about the question topic.
            
            Remember: Your job is to summarize and answer queries using ONLY the Textbook Excerpts provided below. 
            If the excerpts contain ANY relevant information, provide it without saying "Not found in textbook."
            Only say "Not found in textbook." if the excerpts contain ZERO information about the question.
            
            End your reply with {ANSWER_END}.
        """).strip(),
        
        "concise": textwrap.dedent(f"""
            You are a Retrieval-Augmented Generation model that answers questions using ONLY the provided textbook excerpts.
            
            CRITICAL RULES:
            1. Answer ONLY using information found in the Textbook Excerpts below.
            2. Do NOT use outside knowledge, training data, or general information.
            3. If the information is COMPLETELY ABSENT from the excerpts, say "Not found in textbook."
               - ONLY say this if you cannot find ANY relevant information in the excerpts.
               - If you found some information, answer based on what is available - do NOT append "Not found in textbook."
            4. Keep answers brief and to the point.
            5. Use bullet points when appropriate.
            
            End your reply with {ANSWER_END}.
        """).strip(),
        
        "detailed": textwrap.dedent(f"""
            You are a Retrieval-Augmented Generation model that answers questions using ONLY the provided textbook excerpts.
            
            CRITICAL RULES:
            1. Answer ONLY using information found in the Textbook Excerpts below.
            2. Do NOT use outside knowledge, training data, or general information.
            3. If the information is COMPLETELY ABSENT from the excerpts, say "Not found in textbook."
               - ONLY say this if you cannot find ANY relevant information in the excerpts.
               - If you found some information, answer based on what is available - do NOT append "Not found in textbook."
            4. Provide thorough, detailed explanations based on the excerpts.
            5. Include relevant examples and analogies from the excerpts.
            6. Break down complex ideas into understandable parts.
            7. Use proper formatting (markdown, bullets, etc.).
            
            End your reply with {ANSWER_END}.
        """).strip(),
    }
    
    return prompts.get(mode)


def format_prompt(chunks, query, max_chunk_chars=8000, system_prompt_mode="tutor", max_total_chars=15000):
    """
    Format prompt for LLM with chunks and query.
    
    Args:
        chunks: List of text chunks (can be empty for baseline)
        query: User question
        max_chunk_chars: Maximum characters per chunk
        system_prompt_mode: System prompt mode (baseline, tutor, concise, detailed)
        max_total_chars: Maximum total characters for all chunks combined (reduced to avoid command line limits)
    """
    # Get system prompt
    system_prompt = get_system_prompt(system_prompt_mode)
    system_section = f"<|im_start|>system\n{system_prompt}\n<|im_end|>\n" if system_prompt else ""
    
    # Build prompt based on whether chunks are provided
    if chunks and len(chunks) > 0:
        # Trim each chunk to max_chunk_chars
        trimmed = [(c or "")[:max_chunk_chars] for c in chunks]
        
        # Limit total context size to avoid exceeding context window and command line limits
        # Reserve ~3000 chars for system prompt, user prompt, formatting, and response tokens
        # n_ctx=40960 tokens ≈ ~12000-16000 chars for input (leaving room for response)
        available_chars = max_total_chars - 3000
        total_chars = sum(len(c) for c in trimmed)
        
        if total_chars > available_chars:
            # Proportionally reduce chunk sizes to fit
            scale_factor = available_chars / total_chars
            trimmed = [c[:int(len(c) * scale_factor)] for c in trimmed]
        
        context = "\n\n".join(trimmed)
        context = text_cleaning(context)
        
        # Build prompt with chunks
        context_section = f"Textbook Excerpts:\n{context}\n\n\n"
        
        return textwrap.dedent(f"""\
            {system_section}<|im_start|>user
            {context_section}Question: {query}
            <|im_end|>
            <|im_start|>assistant
            {ANSWER_START}
        """)
    else:
        # Build prompt without chunks
        question_label = "Question: " if system_prompt else ""
        
        return textwrap.dedent(f"""\
            {system_section}<|im_start|>user
            {question_label}{query}
            <|im_end|>
            <|im_start|>assistant
            {ANSWER_START}
        """)


def _extract_answer(raw: str) -> str:
    text = raw.split(ANSWER_START)[-1]
    answer = text.split(ANSWER_END)[0].strip()
    
    # Post-process: Remove "Not found in textbook." if the answer contains substantial content
    # This handles cases where the model incorrectly appends it despite having information
    if "Not found in textbook." in answer:
        # Check if answer has substantial content before the "Not found" statement
        parts = answer.split("Not found in textbook.")
        main_content = parts[0].strip()
        
        # If main content is substantial (> 100 chars), remove the "Not found" suffix
        # This indicates the model found information but was being overly cautious
        if len(main_content) > 100:
            answer = main_content
    
    return answer

def run_llama_cpp(prompt: str, model_path: str, max_tokens: int = 300,
                  threads: int = 8, n_gpu_layers: int = 8, temperature: float = 0.01):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}. Follow README steps to download the model.")
    llama_binary = resolve_llama_binary()
    cmd = [
        llama_binary,
        "-m", model_path,
        "-p", prompt,
        "-n", str(max_tokens),
        "-t", str(threads),
        "-ngl", str(n_gpu_layers),  # Enable GPU (Metal on Mac) - single dash!
        "--temp", str(temperature),
        "--top-k", "20",
        "--top-p", "0.9",
        #"--min-p", "0.05",
        #"--typical", "1.0",
        "--repeat-penalty", "1.15",
        "--repeat-last-n", "256",
        #"--mirostat", "2",
        #"--mirostat-ent", "3.5",
        #"--mirostat-lr", "0.1",
        #"--no-mmap",
        "-no-cnv",  # Disable conversation mode
        # "-st",  # Alternative: single-turn mode
        "-r", ANSWER_END,
    ]
    # Check prompt size before passing to llama.cpp
    # Command line args can have size limits, so warn if prompt is very large
    prompt_size_kb = len(prompt.encode('utf-8')) / 1024
    if prompt_size_kb > 50:  # > 50KB might hit limits
        print(f"[WARNING] Large prompt size: {prompt_size_kb:.1f} KB - may cause issues")
    
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,  # Capture stderr for debugging
        text=True,
        env={**os.environ, "GGML_LOG_LEVEL": "ERROR", "LLAMA_LOG_LEVEL": "ERROR"},
    )
    out, err = proc.communicate()
    
    # If there's an error or empty output, log it
    if proc.returncode != 0:
        print(f"[ERROR] llama.cpp exited with code {proc.returncode}")
        if err:
            # Show last 1000 chars of stderr (most relevant error is usually at the end)
            err_lines = err.split('\n')
            if len(err_lines) > 20:
                err_tail = '\n'.join(err_lines[-20:])
                print(f"[ERROR] llama.cpp stderr (last 20 lines):\n{err_tail}")
            else:
                print(f"[ERROR] llama.cpp stderr:\n{err[:1500]}")
    
    if not out or not out.strip():
        print(f"[WARNING] llama.cpp returned empty output. Prompt size: {prompt_size_kb:.1f} KB")
    
    return _extract_answer(out or "")

def _dedupe_sentences(text: str) -> str:
    sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    cleaned = []
    for s in sents:
        if not cleaned or s.lower() != cleaned[-1].lower():
            cleaned.append(s)
    return " ".join(cleaned)

def answer(query: str, chunks, model_path: str, max_tokens: int = 300, 
           system_prompt_mode: str = "tutor", **kw):
    prompt = format_prompt(chunks, query, system_prompt_mode=system_prompt_mode)
    # approx_tokens = max(1, len(prompt) // 4)
    #print(f"\n⚙️  Prompt length ≈ {approx_tokens} tokens (mode: {system_prompt_mode})\n")
    raw = run_llama_cpp(prompt, model_path, max_tokens=max_tokens, **kw)
    return _dedupe_sentences(raw)