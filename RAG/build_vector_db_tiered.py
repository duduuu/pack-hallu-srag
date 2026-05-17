"""
벡터 DB 구축 스크립트 - Tier별 인기도 기반 계층화
Tier 1: Top 1,000 (very popular)
Tier 2: Top 1,000-5,000 (popular)
Tier 3: Top 5,000-15,000 (moderate)
"""

import os
import sys
import json
import warnings
import argparse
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


# Tier definitions
TIER_RANGES = {
    'tier1': (0, 1000),          # Top 1,000
    'tier2': (1000, 5000),       # Top 1,000-5,000
    'tier3': (5000, 15000),      # Top 5,000-15,000
}


def load_package_data(jsonl_file: str):
    """JSONL 파일에서 패키지 데이터 로드"""
    packages = []
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                packages.append(json.loads(line))
    return packages


def filter_packages_by_tier(packages: list, tier_name: str):
    """Tier 범위에 해당하는 패키지만 필터링"""
    start_idx, end_idx = TIER_RANGES[tier_name]

    # monthly_downloads 기준으로 정렬 (내림차순)
    sorted_packages = sorted(
        packages,
        key=lambda x: x.get('monthly_downloads', 0),
        reverse=True
    )

    # Tier 범위만큼 슬라이싱
    tier_packages = sorted_packages[start_idx:end_idx]

    print(f"  Tier {tier_name}: {len(tier_packages)} packages")
    print(f"    Download range: {tier_packages[-1].get('monthly_downloads', 0):,} ~ {tier_packages[0].get('monthly_downloads', 0):,}")

    return tier_packages


def create_mixed_tier_packages(packages: list, tier_ratios: dict):
    """
    여러 Tier를 섞어서 패키지 선택

    Args:
        packages: 전체 패키지 리스트
        tier_ratios: Tier별 비율 딕셔너리 (예: {'tier1': 0.8, 'tier2': 0.2})

    Returns:
        Mixed tier packages
    """
    # monthly_downloads 기준으로 정렬
    sorted_packages = sorted(
        packages,
        key=lambda x: x.get('monthly_downloads', 0),
        reverse=True
    )

    mixed_packages = []
    total_count = 0

    for tier_name, ratio in tier_ratios.items():
        start_idx, end_idx = TIER_RANGES[tier_name]
        tier_packages = sorted_packages[start_idx:end_idx]

        # 비율에 맞게 샘플링
        sample_count = int(len(tier_packages) * ratio)
        sampled = tier_packages[:sample_count]

        mixed_packages.extend(sampled)
        total_count += len(sampled)

        print(f"  {tier_name}: {len(sampled)} packages ({ratio*100:.0f}%)")

    print(f"  Total mixed: {total_count} packages")

    return mixed_packages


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


def build_vector_db(packages: list, persist_dir: str, embedding_model: str = "all-MiniLM-L6-v2"):
    """벡터 DB 구축"""

    print(f"Creating documents for {len(packages)} packages...")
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
        downloads = doc.metadata.get('monthly_downloads', 0)
        print(f"  {i}. {pkg_name} ({downloads:,} downloads/month)")

    return db


def main():
    parser = argparse.ArgumentParser(description="Build tiered vector DBs from package data")
    parser.add_argument("--input", default="RAG/package_data_top15000.jsonl",
                       help="Input JSONL file with package data")
    parser.add_argument("--language", default="Python", choices=["Python", "Javascript"],
                       help="Programming language (for naming)")
    parser.add_argument("--tier", choices=['tier1', 'tier2', 'tier3', 'all'], default='all',
                       help="Which tier to build (default: all)")
    parser.add_argument("--mixed", type=str,
                       help="Build mixed tier DB with ratios (e.g., 'tier1:0.8,tier2:0.2')")
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2",
                       help="Embedding model name")

    args = parser.parse_args()

    # 절대 경로로 변환
    script_dir = Path(__file__).parent
    input_file = script_dir.parent / args.input

    if not input_file.exists():
        print(f"Error: Input file not found: {input_file}")
        sys.exit(1)

    print(f"Loading package data from {input_file}...")
    all_packages = load_package_data(str(input_file))
    print(f"Loaded {len(all_packages)} packages\n")

    # Language prefix for output directory
    lang_prefix = "npm_" if args.language == "Javascript" else ""

    # Mixed tier mode
    if args.mixed:
        print(f"Building mixed tier vector DB...")

        # Parse ratios (e.g., "tier1:0.8,tier2:0.2")
        tier_ratios = {}
        for part in args.mixed.split(','):
            tier_name, ratio = part.split(':')
            tier_ratios[tier_name.strip()] = float(ratio)

        # Validate ratios
        total_ratio = sum(tier_ratios.values())
        if abs(total_ratio - 1.0) > 0.01:
            print(f"Warning: Ratios sum to {total_ratio:.2f}, not 1.0")

        print(f"Tier ratios: {tier_ratios}")

        # Create mixed packages
        mixed_packages = create_mixed_tier_packages(all_packages, tier_ratios)

        # Build output directory name
        ratio_str = "_".join([f"{t}{int(r*100)}" for t, r in tier_ratios.items()])
        output_dir = script_dir / f"chroma_db_{lang_prefix}top15000_mixed_{ratio_str}"

        build_vector_db(
            packages=mixed_packages,
            persist_dir=str(output_dir),
            embedding_model=args.embedding_model
        )

        return

    # Single or all tier mode
    tiers_to_build = ['tier1', 'tier2', 'tier3'] if args.tier == 'all' else [args.tier]

    for tier_name in tiers_to_build:
        print(f"\n{'='*80}")
        print(f"Building {tier_name.upper()} vector DB")
        print(f"{'='*80}\n")

        # Filter packages for this tier
        tier_packages = filter_packages_by_tier(all_packages, tier_name)

        # Build output directory
        output_dir = script_dir / f"chroma_db_{lang_prefix}top15000_{tier_name}"

        # Build vector DB
        build_vector_db(
            packages=tier_packages,
            persist_dir=str(output_dir),
            embedding_model=args.embedding_model
        )

    print(f"\n{'='*80}")
    print("✓ All tier vector databases built successfully!")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
