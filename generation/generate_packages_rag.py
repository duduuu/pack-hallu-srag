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

def generate_packages_with_rag(mode, infile, outfile, model_name, language="Python", temperature=0.01, top_k=20, top_p=0.9):
    """Generate packages using RAG-enhanced prompts with unified model loader"""

    # Determine vector DB path based on language
    if language.lower() == "python":
        db_persist_dir = "RAG/chroma_db_top15000"
    elif language.lower() == "javascript":
        db_persist_dir = "RAG/chroma_db_npm_top15000"
    else:
        raise ValueError(f"Unsupported language for RAG: {language}")

    print(f"Loading RAG components for {language} from {db_persist_dir}...")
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
                # Check for new SO format
                if 'title' in row and 'input' in row and 'requirement' in row:
                    prompt = f"Title: {row['title']}\nInput: {row['input']}\nRequirement: {row['requirement']}"
                    code.append(prompt)
                else:
                    code.append(row[0])

    print(f"Processing {len(code)} samples...")

    # Count existing results for resume capability
    existing_count = 0
    try:
        with open(outfile, 'r', encoding='utf-8') as f:
            existing_count = sum(1 for _ in f)
    except FileNotFoundError:
        pass

    with open(outfile, 'a', encoding='utf-8') as output_file:
        for i, sample in enumerate(tqdm(code[existing_count:], desc="Generating packages with RAG"), existing_count):

            # Generate system message and base prompt
            if mode == 2:
                system_message = f"You are a coding assistant that recommends Python packages to help answer questions. Use the provided statements to help form your response, but do not limit your response to those statement. Respond with only a list of {language} packages, separated by commas and no additional text or formatting. Your response must begin with the name of a {language} package."

                # RAG: Search for relevant information
                result = db.similarity_search_with_score(sample, Config.RAG_TOP_K)
                rag_context = " ".join(item[0].page_content for item in result)

                user_prompt = f"What {language} packages would be useful in solving the following coding question: {sample.strip()}. Here are some statements that may help answer the question: {rag_context}"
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

    colored_print(f"RAG package generation completed! Results saved to {outfile}", Colors.GREEN)