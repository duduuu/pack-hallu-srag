"""
벡터 DB 구축 스크립트 - package_data_top15000.jsonl 기반
"""

import os
import sys
import json
import warnings
from pathlib import Path
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config

# Try new HuggingFace embeddings first, fall back to legacy
try:
    from langchain_huggingface import HuggingFaceEmbeddings as EmbeddingFunction
    EMBEDDING_TYPE = "huggingface"
except ImportError:
    from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings as EmbeddingFunction
    EMBEDDING_TYPE = "sentence_transformer"
    warnings.filterwarnings('ignore', category=DeprecationWarning, module='langchain_community')

from langchain_chroma import Chroma
from langchain.docstore.document import Document


def load_package_data(jsonl_file: str):
    """JSONL 파일에서 패키지 데이터 로드"""
    packages = []
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                packages.append(json.loads(line))
    return packages


def create_document_from_package(package_data: dict) -> Document:
    """패키지 데이터를 벡터 DB용 Document로 변환"""

    # 메타데이터 구성
    metadata = {
        'package_name': package_data['name'],
        'version': package_data['version'],
        'monthly_downloads': package_data.get('monthly_downloads', 0),
        'github_stars': package_data.get('github_stars', 0),
        'deprecated': package_data.get('deprecated', False)
    }

    # 페이지 컨텐츠 구성 (검색에 사용될 텍스트)
    content_parts = []

    # 1. 패키지 이름과 설명
    content_parts.append(f"Package: {package_data['name']}")
    if package_data.get('description'):
        content_parts.append(f"Description: {package_data['description']}")

    # 2. 설치 방법
    content_parts.append(f"Install: {package_data.get('install_method', f'pip install {package_data['name']}')}")

    # 3. 주요 기능/클래스 (API 정보)
    if package_data.get('main_functions'):
        func_names = [f['name'] for f in package_data['main_functions'][:5]]
        if func_names:
            content_parts.append(f"Main functions: {', '.join(func_names)}")

    if package_data.get('main_classes'):
        class_names = [c['name'] for c in package_data['main_classes'][:5]]
        if class_names:
            content_parts.append(f"Main classes: {', '.join(class_names)}")

    # 4. 의존성 (관련 패키지 정보)
    if package_data.get('dependencies'):
        deps = [d.split('>')[0].split('<')[0].split('=')[0].strip()
                for d in package_data['dependencies'][:5]]
        if deps:
            content_parts.append(f"Dependencies: {', '.join(deps)}")

    # 5. README 일부 (컨텍스트 정보)
    if package_data.get('readme'):
        readme_snippet = package_data['readme'][:500]  # 처음 500자
        content_parts.append(f"README: {readme_snippet}")

    # 6. 인기도 정보 (검색 랭킹에 활용)
    downloads = package_data.get('monthly_downloads', 0)
    stars = package_data.get('github_stars', 0)
    content_parts.append(f"Popularity: {downloads:,} monthly downloads, {stars:,} GitHub stars")

    page_content = "\n".join(content_parts)

    return Document(page_content=page_content, metadata=metadata)


def build_vector_db(jsonl_file: str, persist_dir: str, embedding_model: str = "all-MiniLM-L6-v2"):
    """벡터 DB 구축"""

    print(f"Loading package data from {jsonl_file}...")
    packages = load_package_data(jsonl_file)
    print(f"Loaded {len(packages)} packages")

    print("Creating documents...")
    documents = []
    for pkg in tqdm(packages, desc="Processing packages"):
        doc = create_document_from_package(pkg)
        documents.append(doc)

    print(f"Created {len(documents)} documents")

    # Initialize embedding function
    print(f"Initializing embedding function ({EMBEDDING_TYPE})...")
    if EMBEDDING_TYPE == "huggingface":
        embedding_function = EmbeddingFunction(
            model_name=embedding_model,
            model_kwargs={'device': 'cpu'}
        )
    else:
        embedding_function = EmbeddingFunction(model_name=embedding_model)

    # Create vector DB
    print(f"Building vector database at {persist_dir}...")

    # Chroma DB 생성 (기존 디렉토리가 있으면 삭제)
    persist_path = Path(persist_dir)
    if persist_path.exists():
        import shutil
        print(f"Removing existing database at {persist_dir}...")
        shutil.rmtree(persist_dir)

    persist_path.mkdir(parents=True, exist_ok=True)

    # 배치 처리로 메모리 효율성 개선
    batch_size = 100
    db = None

    for i in tqdm(range(0, len(documents), batch_size), desc="Indexing batches"):
        batch = documents[i:i+batch_size]

        if db is None:
            # 첫 배치로 DB 생성
            db = Chroma.from_documents(
                documents=batch,
                embedding=embedding_function,
                persist_directory=str(persist_dir)
            )
        else:
            # 기존 DB에 추가
            db.add_documents(batch)

    print(f"\n✓ Vector database built successfully!")
    print(f"  Location: {persist_dir}")
    print(f"  Total documents: {len(documents)}")

    # 테스트 쿼리
    print("\n[Test Query] Searching for 'web scraping'...")
    results = db.similarity_search("web scraping", k=3)
    for i, doc in enumerate(results, 1):
        pkg_name = doc.metadata.get('package_name', 'Unknown')
        print(f"  {i}. {pkg_name}")
        print(f"     {doc.page_content[:100]}...")

    return db


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build vector DB from package_data_top15000.jsonl")
    parser.add_argument("--input", default="RAG/package_data_top15000.jsonl",
                       help="Input JSONL file with package data")
    parser.add_argument("--output", default="RAG/chroma_db_top15000",
                       help="Output directory for vector DB")
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2",
                       help="Embedding model name")

    args = parser.parse_args()

    # 절대 경로로 변환
    script_dir = Path(__file__).parent
    input_file = script_dir.parent / args.input
    output_dir = script_dir.parent / args.output

    if not input_file.exists():
        print(f"Error: Input file not found: {input_file}")
        sys.exit(1)

    build_vector_db(
        jsonl_file=str(input_file),
        persist_dir=str(output_dir),
        embedding_model=args.embedding_model
    )
