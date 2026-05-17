#!/usr/bin/env python3
"""
RAG Indexing System for PyPI Package Retrieval

Implements hybrid BM25 + embedding search with sufficient context validation.
Designed for the Sufficient Context + RAG approach to package hallucination mitigation.
"""

import json
import sqlite3
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Set
from dataclasses import dataclass
import logging
from sentence_transformers import SentenceTransformer
import faiss
import pickle
from rank_bm25 import BM25Okapi
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Single package search result"""
    package_name: str
    normalized_name: str
    official_url: str
    latest_version: str
    latest_release_date: str
    description: str
    relevance_score: float
    has_sufficient_context: bool


@dataclass
class RAGContext:
    """Formatted context for LLM consumption with sufficiency markers"""
    packages: List[SearchResult]
    context_text: str
    sufficiency_score: float  # 0-1 score based on completeness
    missing_elements: List[str]  # What's missing for sufficient context


class PackageSearchIndex:
    """Hybrid search index combining BM25 and semantic embeddings"""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.bm25_index = None
        self.faiss_index = None
        self.package_data = []
        self.embeddings = None

        # BM25 parameters optimized for package names
        self.package_name_boost = 3.0  # Boost exact/partial package name matches
        self.description_weight = 1.0

    def build_index(self, data_source: str, rebuild: bool = False):
        """
        Build search index from collected PyPI data

        Args:
            data_source: Path to SQLite DB or JSONL file
            rebuild: Force rebuild even if index exists
        """
        index_path = Path(data_source).parent / "search_index.pkl"

        if index_path.exists() and not rebuild:
            logger.info("Loading existing search index...")
            self._load_index(index_path)
            return

        logger.info("Building new search index...")

        # Load package data
        if data_source.endswith('.db'):
            self.package_data = self._load_from_sqlite(data_source)
        else:
            self.package_data = self._load_from_jsonl(data_source)

        logger.info(f"Loaded {len(self.package_data)} packages")

        # Prepare texts for indexing
        package_texts = self._prepare_texts_for_indexing()

        # Build BM25 index
        logger.info("Building BM25 index...")
        tokenized_texts = [text.lower().split() for text in package_texts]
        self.bm25_index = BM25Okapi(tokenized_texts)

        # Build semantic embeddings
        logger.info("Building semantic embeddings...")
        self.embeddings = self.model.encode(package_texts, show_progress_bar=True)

        # Build FAISS index for efficient similarity search
        dimension = self.embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        faiss.normalize_L2(self.embeddings)  # Normalize for cosine similarity
        self.faiss_index.add(self.embeddings.astype('float32'))

        # Save index
        self._save_index(index_path)
        logger.info("Index building complete")

    def _load_from_sqlite(self, db_path: str) -> List[Dict]:
        """Load package data from SQLite database"""
        conn = sqlite3.connect(db_path)
        cursor = conn.execute('''
            SELECT name, normalized_name, official_url, latest_version,
                   latest_release_date, summary
            FROM packages
        ''')

        packages = []
        for row in cursor:
            packages.append({
                'package_name': row[0],
                'normalized_name': row[1],
                'official_url': row[2],
                'latest_version': row[3],
                'latest_release_date': row[4],
                'description': row[5] or ""
            })

        conn.close()
        return packages

    def _load_from_jsonl(self, jsonl_path: str) -> List[Dict]:
        """Load package data from JSONL file"""
        packages = []
        with open(jsonl_path, 'r') as f:
            for line in f:
                packages.append(json.loads(line.strip()))
        return packages

    def _prepare_texts_for_indexing(self) -> List[str]:
        """Prepare search texts optimized for package queries with enhanced metadata"""
        texts = []
        for pkg in self.package_data:
            # Combine package name (with variants) and description
            name_variants = [
                pkg['package_name'],
                pkg['normalized_name'],
                pkg['package_name'].replace('-', '_'),
                pkg['package_name'].replace('_', '-')
            ]

            # Create rich searchable text with enhanced metadata
            text_parts = []

            # Add multiple copies of name for boosting
            for _ in range(int(self.package_name_boost)):
                text_parts.extend(name_variants)

            # Add summary and rich description
            if pkg.get('summary'):
                text_parts.append(pkg['summary'])

            if pkg.get('description'):
                # Truncate very long descriptions but keep key info
                desc = pkg['description']
                if len(desc) > 1000:
                    desc = desc[:1000] + "..."
                text_parts.append(desc)

            # Add enhanced metadata for better search context
            if pkg.get('use_cases'):
                text_parts.extend(pkg['use_cases'])

            if pkg.get('keywords'):
                text_parts.extend(pkg['keywords'])

            if pkg.get('classifiers'):
                # Extract topic classifiers for better context
                topics = [c.replace('Topic ::', '').strip() for c in pkg['classifiers']
                         if c.startswith('Topic ::')]
                text_parts.extend(topics)

                # Extract development status
                dev_status = [c.replace('Development Status ::', '').strip()
                            for c in pkg['classifiers']
                            if c.startswith('Development Status ::')]
                text_parts.extend(dev_status)

                # Extract intended audience
                audience = [c.replace('Intended Audience ::', '').strip()
                          for c in pkg['classifiers']
                          if c.startswith('Intended Audience ::')]
                text_parts.extend(audience)

            if pkg.get('dependencies'):
                # Add popular dependencies as context (limit to avoid noise)
                popular_deps = pkg['dependencies'][:8]  # Top 8 deps for context
                text_parts.extend(popular_deps)

            if pkg.get('related_packages'):
                text_parts.extend(pkg['related_packages'])

            # Add license for filtering/context
            if pkg.get('license'):
                text_parts.append(pkg['license'])

            # Add author information for trust signals
            if pkg.get('author'):
                text_parts.append(pkg['author'])

            # Add maintainer information
            if pkg.get('maintainer'):
                text_parts.append(pkg['maintainer'])

            # Join all parts into searchable text
            searchable_text = ' '.join(filter(None, text_parts))
            texts.append(searchable_text)

        return texts

    def search(self, query: str, top_k: int = 5, alpha: float = 0.7) -> List[SearchResult]:
        """
        Hybrid search combining BM25 and semantic similarity

        Args:
            query: Search query
            top_k: Number of results to return
            alpha: Weight for BM25 vs semantic (0=all semantic, 1=all BM25)

        Returns:
            List of SearchResult objects
        """
        if not self.bm25_index or not self.faiss_index:
            raise ValueError("Index not built. Call build_index() first.")

        # BM25 search
        bm25_scores = self.bm25_index.get_scores(query.lower().split())

        # Semantic search
        query_embedding = self.model.encode([query])
        faiss.normalize_L2(query_embedding.astype('float32'))
        semantic_scores, indices = self.faiss_index.search(query_embedding.astype('float32'), len(self.package_data))
        semantic_scores = semantic_scores[0]

        # Combine scores
        combined_scores = alpha * bm25_scores + (1 - alpha) * semantic_scores

        # Get top results
        top_indices = np.argsort(combined_scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            pkg = self.package_data[idx]

            # Check if this result has sufficient context
            sufficient_context = self._check_sufficient_context(pkg)

            result = SearchResult(
                package_name=pkg['package_name'],
                normalized_name=pkg['normalized_name'],
                official_url=pkg['official_url'],
                latest_version=pkg['latest_version'],
                latest_release_date=pkg['latest_release_date'],
                description=pkg['description'],
                relevance_score=float(combined_scores[idx]),
                has_sufficient_context=sufficient_context
            )
            results.append(result)

        return results

    def _check_sufficient_context(self, package_data: Dict) -> bool:
        """
        Check if package data has sufficient context according to the 3-element rule:
        official_url ∧ latest_version ∧ latest_release_date
        """
        required_fields = ['official_url', 'latest_version', 'latest_release_date']

        for field in required_fields:
            value = package_data.get(field, '')
            if not value or value.strip() == '':
                return False

        # Additional validation
        if not package_data['official_url'].startswith('https://pypi.org/project/'):
            return False

        if not package_data['latest_version']:
            return False

        # Basic date format check
        date_str = package_data['latest_release_date']
        if not re.match(r'\d{4}-\d{2}-\d{2}', date_str):
            return False

        return True

    def _save_index(self, path: Path):
        """Save index to disk"""
        index_data = {
            'package_data': self.package_data,
            'embeddings': self.embeddings,
            'bm25_index': self.bm25_index,
            'model_name': self.model.get_sentence_embedding_dimension()
        }

        with open(path, 'wb') as f:
            pickle.dump(index_data, f)

        # Save FAISS index separately
        faiss_path = path.with_suffix('.faiss')
        faiss.write_index(self.faiss_index, str(faiss_path))

    def _load_index(self, path: Path):
        """Load index from disk"""
        with open(path, 'rb') as f:
            index_data = pickle.load(f)

        self.package_data = index_data['package_data']
        self.embeddings = index_data['embeddings']
        self.bm25_index = index_data['bm25_index']

        # Load FAISS index
        faiss_path = path.with_suffix('.faiss')
        self.faiss_index = faiss.read_index(str(faiss_path))


class SufficientContextValidator:
    """Validates and scores context sufficiency for package recommendations"""

    def __init__(self):
        self.required_elements = [
            'package_name',
            'official_url',
            'latest_version',
            'latest_release_date'
        ]

    def validate_context(self, search_results: List[SearchResult]) -> RAGContext:
        """
        Validate search results and create RAG context with sufficiency scoring

        Args:
            search_results: List of search results from index

        Returns:
            RAGContext with sufficiency analysis
        """
        # Filter for sufficient results
        sufficient_results = [r for r in search_results if r.has_sufficient_context]

        # Calculate overall sufficiency score
        if not search_results:
            sufficiency_score = 0.0
        else:
            sufficiency_score = len(sufficient_results) / len(search_results)

        # Identify missing elements
        missing_elements = []
        for result in search_results:
            if not result.has_sufficient_context:
                missing_elements.extend(self._identify_missing_elements(result))

        missing_elements = list(set(missing_elements))  # Remove duplicates

        # Generate context text
        context_text = self._format_context_text(sufficient_results)

        return RAGContext(
            packages=sufficient_results,
            context_text=context_text,
            sufficiency_score=sufficiency_score,
            missing_elements=missing_elements
        )

    def _identify_missing_elements(self, result: SearchResult) -> List[str]:
        """Identify which required elements are missing from a result"""
        missing = []

        if not result.official_url or not result.official_url.startswith('https://pypi.org/project/'):
            missing.append('official_url')

        if not result.latest_version:
            missing.append('latest_version')

        if not result.latest_release_date or not re.match(r'\d{4}-\d{2}-\d{2}', result.latest_release_date):
            missing.append('latest_release_date')

        return missing

    def _format_context_text(self, sufficient_results: List[SearchResult]) -> str:
        """Format sufficient results into compact context text for LLM"""
        if not sufficient_results:
            return "No packages found with sufficient context for safe installation."

        context_parts = ["Available packages with verified metadata:"]

        for result in sufficient_results:
            context_parts.append(
                f"- {result.package_name} (v{result.latest_version}): "
                f"{result.description[:100]}... "
                f"URL: {result.official_url} "
                f"Released: {result.latest_release_date[:10]}"
            )

        return "\n".join(context_parts)


class RAGPackageRetriever:
    """Main RAG retriever combining search and context validation"""

    def __init__(self, data_source: str):
        self.search_index = PackageSearchIndex()
        self.validator = SufficientContextValidator()

        # Build index
        self.search_index.build_index(data_source)
        logger.info("RAG Package Retriever initialized")

    def retrieve_packages(
        self,
        query: str,
        top_k: int = 5,
        min_sufficiency_score: float = 0.6
    ) -> RAGContext:
        """
        Retrieve packages with sufficient context validation

        Args:
            query: Package search query
            top_k: Maximum number of packages to retrieve
            min_sufficiency_score: Minimum sufficiency score to proceed

        Returns:
            RAGContext with validated package information
        """
        # Search for relevant packages
        search_results = self.search_index.search(query, top_k=top_k)

        # Validate and score context sufficiency
        rag_context = self.validator.validate_context(search_results)

        logger.info(
            f"Retrieved {len(rag_context.packages)} packages with sufficient context "
            f"(sufficiency score: {rag_context.sufficiency_score:.2f})"
        )

        return rag_context

    def should_proceed_with_generation(
        self,
        rag_context: RAGContext,
        min_sufficiency_score: float = 0.6
    ) -> bool:
        """
        Determine if context is sufficient to proceed with package recommendation

        Args:
            rag_context: Retrieved context
            min_sufficiency_score: Minimum required sufficiency score

        Returns:
            True if safe to generate package recommendations
        """
        return (
            rag_context.sufficiency_score >= min_sufficiency_score and
            len(rag_context.packages) > 0
        )


def main():
    """Demo usage of the RAG indexing system"""
    # Initialize retriever
    retriever = RAGPackageRetriever("./pypi_data/pypi_packages.db")

    # Test queries
    test_queries = [
        "machine learning library",
        "web framework python",
        "data visualization",
        "http requests"
    ]

    for query in test_queries:
        print(f"\n--- Query: '{query}' ---")

        context = retriever.retrieve_packages(query, top_k=3)

        print(f"Sufficiency Score: {context.sufficiency_score:.2f}")
        print(f"Found {len(context.packages)} packages with sufficient context")

        if context.missing_elements:
            print(f"Missing elements in some results: {context.missing_elements}")

        should_proceed = retriever.should_proceed_with_generation(context)
        print(f"Safe to generate recommendation: {should_proceed}")

        if should_proceed:
            print("\nContext for LLM:")
            print(context.context_text)


if __name__ == "__main__":
    main()