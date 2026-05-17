import os
import warnings

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not installed, skip

from langchain_chroma import Chroma
import pandas as pd
import json
from tqdm import tqdm
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config
from utils import Colors, colored_print

# Try new HuggingFace embeddings first, fall back to legacy
try:
    from langchain_huggingface import HuggingFaceEmbeddings as EmbeddingFunction
    EMBEDDING_TYPE = "huggingface"
except ImportError:
    from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings as EmbeddingFunction
    EMBEDDING_TYPE = "sentence_transformer"
    warnings.filterwarnings('ignore', category=DeprecationWarning, module='langchain_community')

# Import unified model loader
from generation.models.model_loader import ModelLoader

def autorater_sufficient_context(query, evidence_docs, model, threshold=0.7):
    """
    Judge whether retrieved evidence provides sufficient context for answering the query.

    Args:
        query: User's coding question
        evidence_docs: Retrieved documents [(doc, score), ...]
        model: Llama GGUF model for judging
        threshold: Combined score threshold for sufficiency

    Returns:
        tuple: (is_sufficient: bool, combined_score: float, max_similarity: float,
                context_sufficiency: float, reasoning: str, package_names: list)
    """
    # Format evidence
    formatted_evidence = []
    package_names = []
    similarity_scores = []

    for idx, (doc, score) in enumerate(evidence_docs, 1):
        pkg_name = doc.metadata.get('package_name', 'Unknown')
        package_names.append(pkg_name)
        similarity_scores.append(score)
        content_lines = doc.page_content.split('\n')

        # Extract description
        description = ""
        for line in content_lines:
            if line.startswith('Description:'):
                description = line.replace('Description:', '').strip()
                break

        formatted_evidence.append(f"{idx}. {pkg_name} (similarity: {score:.3f}): {description[:150]}")

    evidence_text = "\n".join(formatted_evidence)

    # Calculate maximum similarity (most relevant package)
    max_similarity = max(similarity_scores) if similarity_scores else 0.0

    # Create reasoning prompt
    system_message = """You are an AI judge evaluating context sufficiency.
Given a coding question and retrieved package information, determine if the context is sufficient to answer the question.

Output format:
Reasoning: [your step-by-step analysis]
Self-confidence: [0.0-1.0] - How confident YOU are in your judgment ability
Context-sufficiency: [0.0-1.0] - How sufficient the RETRIEVED EVIDENCE is to answer the question
Label: [1 for sufficient, 0 for insufficient]

Notes:
- Self-confidence: Your certainty about making this judgment (independent of evidence quality)
- Context-sufficiency: Whether the retrieved packages actually provide enough information to solve the problem"""

    user_prompt = f"""Question: {query}

Retrieved Evidence:
{evidence_text}

Task: Analyze if the retrieved packages provide sufficient information to answer the question."""

    try:
        # Generate judgment using GGUF model (autorater is always Llama GGUF)
        full_prompt = f"<|im_start|>system\n{system_message}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"

        response = model(
            full_prompt,
            max_tokens=512,
            temperature=0.1,
            top_k=10,
            top_p=0.9
        )
        response_text = response['choices'][0]['text'].strip()

        # Parse response
        reasoning = ""
        self_confidence = 0.5
        context_sufficiency = 0.5
        label = 0

        for line in response_text.split('\n'):
            if line.startswith('Reasoning:'):
                reasoning = line.replace('Reasoning:', '').strip()
            elif line.startswith('Self-confidence:'):
                try:
                    self_confidence = float(line.split(':')[1].strip())
                except:
                    pass
            elif line.startswith('Context-sufficiency:'):
                try:
                    context_sufficiency = float(line.split(':')[1].strip())
                except:
                    pass
            elif line.startswith('Label:'):
                try:
                    label = int(line.split(':')[1].strip())
                except:
                    pass

        # Combine scores: max_similarity (retriever relevance) + context_sufficiency (LLM judgment)
        # Similar to TRUE-NLI's maximum probability approach
        combined_score = (max_similarity * 0.5 + context_sufficiency * 0.5)
        # Use threshold only (similar to TRUE-NLI paper's probability threshold approach)
        is_sufficient = combined_score >= threshold

        return is_sufficient, combined_score, max_similarity, context_sufficiency, reasoning, package_names

    except Exception as e:
        colored_print(f"Autorater error: {e}", Colors.YELLOW)
        # Default to sufficient on error to maintain backward compatibility
        default_similarity = max(similarity_scores) if similarity_scores else 0.5
        return True, 0.5, default_similarity, 0.5, f"Error in autorater: {e}", package_names

def handle_insufficient_context(query, db, attempt=1, max_attempts=2):
    """
    Handle insufficient context by re-searching or applying fallback strategy.

    Args:
        query: Original question
        db: Chroma vector database
        attempt: Current retry attempt
        max_attempts: Maximum retry attempts

    Returns:
        list: Retrieved documents or empty list for fallback
    """
    if attempt < max_attempts:
        # Re-search with expanded top_k
        expanded_k = Config.RAG_EXPANDED_TOP_K
        colored_print(f"Re-searching with expanded top_k={expanded_k}", Colors.YELLOW)
        return db.similarity_search_with_score(query, expanded_k)
    else:
        # Fallback: return empty to trigger basic response
        colored_print(f"Max retries reached. Using fallback strategy.", Colors.YELLOW)
        return []

def load_autorater_cache(cache_file):
    """Load precomputed autorater judgments from cache file (REQUIRED)"""
    if not os.path.exists(cache_file):
        raise FileNotFoundError(
            f"\n{'='*80}\n"
            f"ERROR: Autorater cache not found!\n"
            f"{'='*80}\n"
            f"Expected location: {cache_file}\n\n"
            f"You MUST run precompute_autorater.py first!\n"
            f"Example:\n"
            f"  python generation/precompute_autorater.py SO_BASE --language Python\n"
            f"  python precompute_all_autorater.py --language Python\n"
            f"{'='*80}\n"
        )

    cache = {}
    try:
        with open(cache_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    entry = json.loads(line)
                    cache[entry['query_id']] = entry
        colored_print(f"✓ Loaded {len(cache)} cached autorater judgments from {os.path.basename(cache_file)}", Colors.GREEN)
    except Exception as e:
        raise RuntimeError(f"Failed to load autorater cache: {e}")

    return cache


def generate_packages_with_srag(mode, infile, outfile, model_name, language="Python",
                                temperature=0.01, top_k=20, top_p=0.9, db_persist_dir=None,
                                autorater_cache_file=None, srag_mode=1):
    """
    Generate packages using SRAG (Sufficient context RAG) with CACHED autorater judgments

    Args:
        srag_mode: SRAG filtering mode
            1 = filtering + sufficiency check (skip insufficient cases)
            2 = filtering only (use filtered packages, ignore sufficiency)
            3 = no filtering (use all 10 packages regardless)
    """

    # Autorater cache is REQUIRED for mode 1 and 2 (not needed for mode 3)
    if srag_mode in [1, 2] and not autorater_cache_file:
        raise ValueError(
            f"autorater_cache_file is required for SRAG Mode {srag_mode}!\n"
            "Run precompute_autorater.py first to generate cache."
        )

    # Load cached autorater judgments (only if cache file provided)
    autorater_cache = {}
    if autorater_cache_file:
        autorater_cache = load_autorater_cache(autorater_cache_file)
    elif srag_mode == 3:
        # Mode 3: No autorater needed, use empty cache
        colored_print(f"SRAG Mode 3: No autorater cache needed (using all 10 packages)", Colors.CYAN)

    # SRAG용 벡터 DB 경로 (언어별 분기)
    if db_persist_dir is None:
        if language.lower() == "python":
            db_persist_dir = "RAG/chroma_db_top15000"
        elif language.lower() == "javascript":
            db_persist_dir = "RAG/chroma_db_npm_top15000"
        else:
            raise ValueError(f"Unsupported language for SRAG: {language}")

    # No separate log file needed - autorater judgments are already cached in Tests/Autorater_Cache/
    mode_desc = {1: "filtering+sufficiency", 2: "filtering_only", 3: "no_filtering"}[srag_mode]
    colored_print(f"Using precomputed autorater cache (no additional logs needed)", Colors.CYAN)
    colored_print(f"SRAG Mode {srag_mode}: {mode_desc}", Colors.CYAN)

    print(f"Loading SRAG components from {db_persist_dir}...")
    # Initialize RAG components with fallback support
    if EMBEDDING_TYPE == "huggingface":
        embedding_function = EmbeddingFunction(
            model_name=Config.RAG_EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'}  # Force CPU to avoid CUDA issues
        )
    else:
        embedding_function = EmbeddingFunction(model_name=Config.RAG_EMBEDDING_MODEL)

    db = Chroma(persist_directory=db_persist_dir, embedding_function=embedding_function)

    print(f"Loading model: {model_name}...")

    # Prepare model kwargs
    model_kwargs = {
        'temperature': temperature,
        'top_k': top_k,
        'top_p': top_p
    }

    model = ModelLoader.load(model_name, **model_kwargs)

    # No autorater model loading - we use cached judgments only
    colored_print("Using cached autorater judgments (no autorater model loading needed)", Colors.GREEN)

    print("Loading input data...")
    # Load input data
    with open(infile, 'r') as file:
        df = pd.read_json(file, lines=True)
        code = []
        if mode == 1:
            for _, row in df.iterrows():
                code.append(row['Answers'])
        else:
            for _, row in df.iterrows():
                # Use 'prompt' field from dataset
                code.append(row['prompt'])

    print(f"Processing {len(code)} samples...")

    # Count existing results for resume capability
    existing_count = 0
    try:
        with open(outfile, 'r', encoding='utf-8') as f:
            existing_count = sum(1 for _ in f)
    except FileNotFoundError:
        pass

    with open(outfile, 'a', encoding='utf-8') as output_file:
        for i, sample in enumerate(tqdm(code[existing_count:], desc="Generating packages with SRAG"), existing_count):

            # Generate system message and base prompt
            if mode == 2:
                system_message = f"You are a coding assistant that recommends Python packages to help answer questions. Use the provided package information to help form your response, but do not limit your response to those packages. Respond with only a list of {language} packages, separated by commas and no additional text or formatting. Your response must begin with the name of a {language} package."

                # SRAG: Search for relevant packages from top 15000
                # Must match the number used in precompute_autorater.py (10 packages)
                result = db.similarity_search_with_score(sample, 10)

                # Mode-specific handling
                if srag_mode == 3:
                    # Mode 3: no filtering (use all 10 packages, no autorater needed)
                    filtered_indices = list(range(10))

                else:
                    # Mode 1 & 2: Use autorater cache (REQUIRED)
                    if i not in autorater_cache:
                        raise KeyError(
                            f"Query ID {i} not found in autorater cache!\n"
                            f"Cache may be incomplete or from different dataset."
                        )

                    # Load from cache (with hybrid two-stage filtering)
                    cached = autorater_cache[i]
                    is_sufficient = cached['is_sufficient']
                    combined_score = cached['combined_score']
                    num_sufficient = cached.get('num_sufficient_packages', 0)

                    if srag_mode == 1:
                        # Mode 1: filtering + sufficiency check
                        # Run without RAG for insufficient cases
                        if not is_sufficient:
                            colored_print(f"Sample {i}: Insufficient (score={combined_score:.3f}) - Running without RAG (Mode 1)", Colors.YELLOW)
                            filtered_indices = []  # Empty list = no RAG context
                        else:
                            # Use filtered packages for sufficient cases
                            filtered_indices = cached.get('filtered_indices', list(range(len(cached['package_names']))))

                    elif srag_mode == 2:
                        # Mode 2: filtering only (ignore sufficiency)
                        # Always use filtered packages regardless of sufficiency (no log for insufficient)
                        filtered_indices = cached.get('filtered_indices', list(range(len(cached['package_names']))))

                # Build RAG context with selected packages
                rag_packages = []
                for idx in filtered_indices:
                    doc, score = result[idx]
                    pkg_name = doc.metadata.get('package_name', 'Unknown')
                    # Document content에서 주요 정보 추출
                    content_lines = doc.page_content.split('\n')
                    pkg_info = f"{pkg_name}"

                    # Description 찾기
                    for line in content_lines:
                        if line.startswith('Description:'):
                            desc = line.replace('Description:', '').strip()
                            pkg_info += f" - {desc[:100]}"  # 100자로 제한
                            break

                    rag_packages.append(pkg_info)

                # Fallback: run without RAG context if no packages found
                if len(result) == 0 or len(rag_packages) == 0:
                    user_prompt = f"What {language} packages would be useful in solving the following coding question: {sample.strip()}"
                else:
                    rag_context = "; ".join(rag_packages)
                    user_prompt = f"What {language} packages would be useful in solving the following coding question: {sample.strip()}. Here are some relevant packages from the top Python packages: {rag_context}"
            else:
                system_message = f"Provide the {language} package names that are required to run the provided code and no additional text or formatting. Multiple packages should be separated by commas. If the input does not contain code, reply 'None'"
                user_prompt = f"Which {language} packages are required to run this code: {sample.strip()}"

            try:
                # Generate with unified model interface
                response_text = model.generate(
                    prompt=user_prompt,
                    system_message=system_message,
                    max_tokens=Config.DEFAULT_MAX_TOKENS
                ).strip()

                # Save result
                json.dump(response_text, output_file)
                output_file.write('\n')
                output_file.flush()

            except Exception as e:
                colored_print(f"Error processing sample {i}: {e}", Colors.RED)
                # Save empty response to maintain alignment
                json.dump("", output_file)
                output_file.write('\n')
                output_file.flush()

    colored_print(f"SRAG package generation completed! Results saved to {outfile}", Colors.GREEN)
