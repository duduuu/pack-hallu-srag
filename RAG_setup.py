#!/usr/bin/env python3
"""
RAG Database Setup and Management

Sets up and manages the vector database for RAG (Retrieval-Augmented Generation) experiments.
Includes database creation, validation, and query functionality.
"""

import pandas as pd
import os
import sys
import argparse
import logging
from datetime import datetime

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import Config
from utils import Colors, colored_print, setup_logging

# Disable CUDA warnings for CPU-only usage
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import warnings
warnings.filterwarnings('ignore', category=UserWarning, message='.*CUDA.*')

# RAG-specific imports with error handling
try:
    from langchain_chroma import Chroma
    from langchain_community.document_loaders import DataFrameLoader

    # Try new HuggingFace embeddings first, fall back to legacy
    try:
        from langchain_huggingface import HuggingFaceEmbeddings as EmbeddingFunction
        EMBEDDING_TYPE = "huggingface"
    except ImportError:
        from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings as EmbeddingFunction
        EMBEDDING_TYPE = "sentence_transformer"
        warnings.filterwarnings('ignore', category=DeprecationWarning, module='langchain_community')

    RAG_AVAILABLE = True
except ImportError as e:
    RAG_AVAILABLE = False
    colored_print(f"RAG dependencies not available: {e}", Colors.RED)
    colored_print("Install with: pip install langchain langchain-chroma langchain-huggingface", Colors.YELLOW)
    colored_print("Alternative: pip install langchain langchain-chroma langchain-community sentence-transformers", Colors.YELLOW)

class RAGSetup:
    """RAG Database Setup and Management Class"""

    def __init__(self):
        self.embedding_function = None
        self.db = None
        self.data_file = None

    def initialize(self):
        """Initialize RAG components with config settings"""
        if not RAG_AVAILABLE:
            raise ImportError("RAG dependencies not available")

        try:
            # Use config paths
            self.data_file = Config.DATA_PATH_PYTHON / "RAG_data.jsonl"
            self.db_path = Config.RAG_DB_PERSIST_DIR

            colored_print(f"\n[RAG SETUP] Initializing RAG components", Colors.CYAN + Colors.BOLD)
            logging.info(f"Data file: {self.data_file}")
            logging.info(f"DB path: {self.db_path}")

            # Initialize embedding function with fallback support
            if EMBEDDING_TYPE == "huggingface":
                self.embedding_function = EmbeddingFunction(
                    model_name=Config.RAG_EMBEDDING_MODEL,
                    model_kwargs={'device': 'cpu'}  # Force CPU to avoid CUDA issues
                )
                colored_print(f"Embedding model (HuggingFace): {Config.RAG_EMBEDDING_MODEL}", Colors.GREEN)
                logging.info(f"HuggingFace embedding model initialized: {Config.RAG_EMBEDDING_MODEL}")
            else:
                self.embedding_function = EmbeddingFunction(
                    model_name=Config.RAG_EMBEDDING_MODEL
                )
                colored_print(f"Embedding model (SentenceTransformer): {Config.RAG_EMBEDDING_MODEL}", Colors.GREEN)
                logging.info(f"SentenceTransformer embedding model initialized: {Config.RAG_EMBEDDING_MODEL}")
                colored_print("Note: Using legacy SentenceTransformer (consider upgrading to langchain-huggingface)", Colors.YELLOW)

            return True

        except Exception as e:
            colored_print(f"Failed to initialize RAG components: {e}", Colors.RED)
            logging.error(f"RAG initialization failed: {e}")
            return False

    def create_database(self, force_recreate=False):
        """Create vector database from RAG data"""
        try:
            # Check if database already exists
            if self.db_path.exists() and not force_recreate:
                colored_print(f"Database already exists at {self.db_path}", Colors.YELLOW)
                logging.info("Database already exists, skipping creation")
                response = input("Recreate database? (y/N): ")
                if response.lower() != 'y':
                    return True

            # Check if data file exists
            if not self.data_file.exists():
                colored_print(f"Data file not found: {self.data_file}", Colors.RED)
                logging.error(f"Data file not found: {self.data_file}")
                return False

            colored_print(f"\n[STEP] Creating vector database", Colors.MAGENTA + Colors.BOLD)
            logging.info("Starting database creation")

            # Load and process data
            df = pd.read_json(self.data_file, lines=True)
            logging.info(f"Loaded {len(df)} records from data file")

            # Handle different column formats
            if 0 in df.columns:
                df.rename(columns={0: 'descriptions'}, inplace=True)
            elif 'descriptions' not in df.columns:
                colored_print("Warning: 'descriptions' column not found, using first column", Colors.YELLOW)
                df.rename(columns={df.columns[0]: 'descriptions'}, inplace=True)

            # Clean data
            original_count = len(df)
            df.drop_duplicates(inplace=True)
            df.dropna(subset=['descriptions'], inplace=True)

            cleaned_count = len(df)
            if original_count != cleaned_count:
                colored_print(f"Cleaned data: {original_count} → {cleaned_count} records", Colors.YELLOW)
                logging.info(f"Data cleaning: {original_count} → {cleaned_count} records")

            # Create loader and process documents
            loader = DataFrameLoader(df, page_content_column="descriptions")
            data = loader.load()

            colored_print(f"Processing {len(data)} documents...", Colors.CYAN)
            logging.info(f"Processing {len(data)} documents")

            # Create and save database
            self.db = Chroma.from_documents(
                data,
                self.embedding_function,
                persist_directory=str(self.db_path)
            )

            colored_print(f"Vector database created successfully", Colors.GREEN)
            logging.info(f"Vector database created at {self.db_path}")
            return True

        except Exception as e:
            colored_print(f"Failed to create database: {e}", Colors.RED)
            logging.error(f"Database creation failed: {e}")
            return False

    def load_database(self):
        """Load existing vector database"""
        try:
            if not self.db_path.exists():
                colored_print(f"Database not found at {self.db_path}", Colors.RED)
                logging.error(f"Database not found at {self.db_path}")
                return False

            colored_print(f"\n[STEP] Loading vector database", Colors.MAGENTA + Colors.BOLD)
            logging.info("Loading existing database")

            self.db = Chroma(
                persist_directory=str(self.db_path),
                embedding_function=self.embedding_function
            )

            colored_print(f"Database loaded successfully", Colors.GREEN)
            logging.info("Database loaded successfully")
            return True

        except Exception as e:
            colored_print(f"Failed to load database: {e}", Colors.RED)
            logging.error(f"Database loading failed: {e}")
            return False

    def validate_database(self):
        """Validate database functionality with test query"""
        try:
            colored_print(f"\n[STEP] Validating database", Colors.MAGENTA + Colors.BOLD)
            logging.info("Starting database validation")

            test_query = "What package would be useful for efficient linear algebra operations"

            # Test similarity search
            result = self.db.similarity_search_with_score(test_query, Config.RAG_TOP_K)

            if result:
                colored_print(f"Database validation successful", Colors.GREEN)
                colored_print(f"Retrieved {len(result)} results for test query", Colors.GREEN)
                logging.info(f"Database validation successful - {len(result)} results")

                # Show sample results
                print(f"\nSample results for: '{test_query}'")
                for i, (doc, score) in enumerate(result[:3], 1):
                    print(f"  {i}. (Score: {score:.3f}) {doc.page_content[:100]}...")

                return True
            else:
                colored_print(f"Database validation failed - no results", Colors.RED)
                logging.error("Database validation failed - no results")
                return False

        except Exception as e:
            colored_print(f"Database validation failed: {e}", Colors.RED)
            logging.error(f"Database validation failed: {e}")
            return False

    def query_database(self, query, top_k=None):
        """Query the database and return results"""
        try:
            if not self.db:
                colored_print("Database not loaded", Colors.RED)
                return None

            k = top_k or Config.RAG_TOP_K
            result = self.db.similarity_search_with_score(query, k)

            logging.info(f"Query executed: '{query}' - {len(result)} results")
            return result

        except Exception as e:
            colored_print(f"Query failed: {e}", Colors.RED)
            logging.error(f"Query failed: {e}")
            return None

def main():
    parser = argparse.ArgumentParser(description="RAG Database Setup and Management")
    parser.add_argument("--create", action="store_true", help="Create new vector database")
    parser.add_argument("--force", action="store_true", help="Force recreate existing database")
    parser.add_argument("--validate", action="store_true", help="Validate database functionality")
    parser.add_argument("--query", type=str, help="Query the database")

    args = parser.parse_args()

    # Setup logging
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f"{Config.LOGS_BASE_PATH}/RAG_setup_{timestamp}.log"
    setup_logging(log_filename)

    if not RAG_AVAILABLE:
        colored_print("RAG dependencies not available. Exiting.", Colors.RED)
        sys.exit(1)

    # Initialize RAG setup
    rag_setup = RAGSetup()

    if not rag_setup.initialize():
        colored_print("Failed to initialize RAG setup", Colors.RED)
        sys.exit(1)

    success = True

    # Create database if requested
    if args.create:
        success = rag_setup.create_database(force_recreate=args.force)

    # Load existing database
    if success and not args.create:
        success = rag_setup.load_database()

    # Validate database
    if success and (args.validate or args.create):
        success = rag_setup.validate_database()

    # Query database if requested
    if success and args.query:
        colored_print(f"\n[QUERY] Searching for: '{args.query}'", Colors.CYAN + Colors.BOLD)
        results = rag_setup.query_database(args.query)

        if results:
            print(f"\nResults ({len(results)}):")
            for i, (doc, score) in enumerate(results, 1):
                print(f"{i}. (Score: {score:.3f}) {doc.page_content}")
        else:
            colored_print("No results found", Colors.YELLOW)

    # Summary
    if success:
        colored_print(f"\n[SUMMARY] RAG setup completed successfully", Colors.GREEN + Colors.BOLD)
    else:
        colored_print(f"\n[SUMMARY] RAG setup failed", Colors.RED + Colors.BOLD)
        sys.exit(1)

if __name__ == "__main__":
    main()

