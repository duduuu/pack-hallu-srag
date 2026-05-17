"""
파이썬 패키지 정보 수집 스크립트
각 패키지에 대한 RAG 참조 데이터를 수집하여 벡터 DB에 저장
"""

import os
import json
import asyncio
import aiohttp
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import re
from tqdm import tqdm
import time


@dataclass
class PackageData:
    """패키지 정보 데이터 클래스"""
    # 기본 정보
    name: str
    version: str
    release_date: str
    deprecated: bool

    # 문서
    description: str
    readme: str
    install_method: str

    # API 정보
    main_functions: List[Dict[str, str]]  # {'name': 'func_name', 'signature': '...', 'example': '...'}
    main_classes: List[Dict[str, str]]

    # 의존성
    dependencies: List[str]
    optional_dependencies: List[str]
    reverse_dependencies_sample: List[str]  # 상위 N개만

    # 인기도
    monthly_downloads: int
    github_stars: int


class PyPICollector:
    """PyPI API를 통한 패키지 정보 수집"""

    PYPI_API = "https://pypi.org/pypi/{package}/json"
    PYPISTATS_API = "https://pypistats.org/api/packages/{package}/recent"

    def __init__(self, libraries_io_key: Optional[str] = None):
        self.libraries_io_key = libraries_io_key
        self.session: Optional[aiohttp.ClientSession] = None

    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()

    async def fetch_pypi_data(self, package_name: str) -> Optional[Dict]:
        """PyPI API에서 패키지 정보 가져오기"""
        url = self.PYPI_API.format(package=package_name)
        try:
            async with self.session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as response:
                if response.status == 200:
                    return await response.json()
                return None
        except Exception:
            return None

    async def fetch_pypistats_downloads(self, package_name: str) -> int:
        """pypistats API에서 월간 다운로드 수 가져오기"""
        url = self.PYPISTATS_API.format(package=package_name)

        try:
            async with self.session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as response:
                if response.status == 404:
                    return 0
                if response.status == 200:
                    data = await response.json()
                    # last_month 데이터 추출
                    last_month = data.get('data', {}).get('last_month', 0)
                    return last_month if last_month else 0
                return 0
        except Exception:
            return 0

    async def fetch_github_stars(self, github_url: str) -> int:
        """GitHub stars 수 가져오기"""
        if not github_url:
            return 0

        # Extract owner/repo from URL
        match = re.search(r'github\.com/([^/]+)/([^/]+)', github_url)
        if not match:
            return 0

        owner, repo = match.groups()
        # Remove trailing slashes and common suffixes
        repo = repo.rstrip('/').split('.git')[0].split('#')[0].split('?')[0]

        api_url = f"https://api.github.com/repos/{owner}/{repo}"

        try:
            headers = {}
            # GitHub token이 환경변수에 있으면 사용 (rate limit 완화)
            github_token = os.environ.get('GITHUB_TOKEN')
            if github_token:
                headers['Authorization'] = f'token {github_token}'

            async with self.session.get(api_url, headers=headers, timeout=aiohttp.ClientTimeout(total=10)) as response:
                if response.status == 200:
                    data = await response.json()
                    stars = data.get('stargazers_count', 0)
                    return stars
                elif response.status == 403:
                    # Rate limit 체크
                    rate_limit_remaining = response.headers.get('X-RateLimit-Remaining', 'unknown')
                    print(f"⚠️  GitHub API rate limit - Remaining: {rate_limit_remaining}")
                    return 0
                elif response.status == 404:
                    # Repository not found (정상 케이스)
                    return 0
                else:
                    print(f"⚠️  GitHub API error {response.status} for {owner}/{repo}")
                    return 0
        except Exception as e:
            print(f"❌ Error fetching GitHub stars for {github_url}: {e}")
            return 0

    def extract_code_examples(self, readme: str) -> List[str]:
        """README에서 코드 예제 추출"""
        # Markdown code blocks 찾기
        code_pattern = r'```python\n(.*?)```'
        examples = re.findall(code_pattern, readme, re.DOTALL)
        return examples[:3]  # 상위 3개만


    async def collect_package_data(self, package_name: str) -> Optional[PackageData]:
        """패키지 전체 정보 수집"""
        # PyPI 기본 정보
        pypi_data = await self.fetch_pypi_data(package_name)
        if not pypi_data:
            return None

        info = pypi_data.get('info', {})
        if not info:
            return None

        # pypistats에서 다운로드 수 가져오기
        monthly_downloads = await self.fetch_pypistats_downloads(package_name)

        # GitHub stars
        project_urls = info.get('project_urls', {}) or {}
        github_url = (project_urls.get('Source') or
                     project_urls.get('Repository') or
                     project_urls.get('Homepage') or
                     info.get('home_page') or '')
        github_stars = await self.fetch_github_stars(github_url) if github_url and 'github.com' in github_url else 0

        # 버전 정보
        releases = pypi_data.get('releases', {})
        latest_version = info.get('version', '')
        release_dates = []
        for version, files in releases.items():
            if files:
                release_dates.append((version, files[0].get('upload_time', '')))
        release_dates.sort(key=lambda x: x[1], reverse=True)
        latest_release_date = release_dates[0][1] if release_dates else ''

        # README/설명
        readme = info.get('description', '') or ''
        description = info.get('summary', '') or ''

        # 의존성
        requires_dist = info.get('requires_dist') or []
        dependencies = []
        optional_dependencies = []

        for dep in requires_dist:
            dep_name = dep.split(';')[0].split('[')[0].strip()
            if 'extra ==' in dep:
                optional_dependencies.append(dep_name)
            else:
                dependencies.append(dep_name)

        # 코드 예제
        code_examples = self.extract_code_examples(readme)

        # 함수/클래스 정보 (README에서 추출)
        main_functions = []
        main_classes = []

        # 간단한 패턴 매칭으로 함수/클래스 찾기
        func_pattern = r'`([a-zA-Z_][a-zA-Z0-9_]*)\((.*?)\)`'
        class_pattern = r'class\s+([A-Z][a-zA-Z0-9_]*)'

        for match in re.finditer(func_pattern, readme):
            func_name = match.group(1)
            signature = match.group(0)
            example = code_examples[0] if code_examples else ''
            main_functions.append({
                'name': func_name,
                'signature': signature,
                'example': example
            })

        for match in re.finditer(class_pattern, readme):
            class_name = match.group(1)
            main_classes.append({
                'name': class_name,
                'signature': f'class {class_name}',
                'example': code_examples[0] if code_examples else ''
            })

        # 역의존성 샘플 (비워둠 - Libraries.io 사용 안함)
        reverse_deps = []

        # Deprecated 체크
        deprecated = 'deprecated' in description.lower() or 'deprecated' in readme.lower()

        return PackageData(
            name=package_name,
            version=latest_version,
            release_date=latest_release_date,
            deprecated=deprecated,
            description=description,
            readme=readme[:2000],  # 처음 2000자만
            install_method=f"pip install {package_name}",
            main_functions=main_functions[:5],
            main_classes=main_classes[:5],
            dependencies=dependencies[:10],
            optional_dependencies=optional_dependencies[:5],
            reverse_dependencies_sample=reverse_deps,
            monthly_downloads=monthly_downloads,
            github_stars=github_stars
        )


def get_processed_packages(output_file: str) -> set:
    """이미 처리된 패키지 목록 로드"""
    processed = set()
    if os.path.exists(output_file):
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        data = json.loads(line)
                        processed.add(data['name'])
        except Exception as e:
            print(f"Warning: Could not read existing data: {e}")
    return processed


async def collect_multiple_packages(package_names: List[str],
                                    output_file: str,
                                    failed_file: str,
                                    libraries_io_key: Optional[str] = None,
                                    rate_limit_delay: float = 0.5):
    """여러 패키지 정보를 수집하여 JSONL 파일로 저장 (하나씩 즉시 저장)"""

    # 이미 처리된 패키지 확인
    processed = get_processed_packages(output_file)

    # 실패한 패키지 목록 로드
    failed = set()
    if os.path.exists(failed_file):
        with open(failed_file, 'r', encoding='utf-8') as f:
            failed = {line.strip() for line in f if line.strip()}

    # 처리할 패키지 = 전체 - (성공 + 실패)
    remaining = [p for p in package_names if p not in processed and p not in failed]

    print(f"Total packages: {len(package_names)}")
    print(f"Already processed: {len(processed)}")
    print(f"Previously failed: {len(failed)}")
    print(f"Remaining: {len(remaining)}")

    collected_count = 0
    failed_count = 0

    # append 모드로 파일 열기
    with open(output_file, 'a', encoding='utf-8') as f, \
         open(failed_file, 'a', encoding='utf-8') as fail_f:

        async with PyPICollector(libraries_io_key) as collector:
            for package_name in tqdm(remaining, desc="Collecting package data"):
                try:
                    data = await collector.collect_package_data(package_name)
                    if data:
                        # 즉시 JSONL 형식으로 저장
                        json.dump(asdict(data), f, ensure_ascii=False)
                        f.write('\n')
                        f.flush()  # 즉시 디스크에 쓰기
                        collected_count += 1
                    else:
                        # PyPI에서 찾지 못한 패키지
                        fail_f.write(f"{package_name}\n")
                        fail_f.flush()
                        failed_count += 1

                    # Rate limiting
                    await asyncio.sleep(rate_limit_delay)

                except Exception:
                    # 기타 에러 발생한 패키지
                    fail_f.write(f"{package_name}\n")
                    fail_f.flush()
                    failed_count += 1
                    continue

    print(f"\nCollection completed!")
    print(f"Newly collected: {collected_count}")
    print(f"Newly failed: {failed_count}")
    print(f"Total successful: {len(processed) + collected_count}")
    print(f"Total failed: {len(failed) + failed_count}")
    print(f"Saved to: {output_file}")
    print(f"Failed packages saved to: {failed_file}")


def load_package_list(input_file: str) -> List[str]:
    """CSV 파일에서 패키지 목록 로드"""
    import csv
    packages = []
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            package_name = row.get('package_name', '').strip()
            if package_name:
                packages.append(package_name)
    return list(set(packages))  # 중복 제거


def load_top_packages(top_file: str, limit: int) -> List[str]:
    """top-pypi-packages.csv에서 상위 N개 패키지 로드"""
    import csv
    packages = []
    with open(top_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= limit:
                break
            package_name = row.get('project', '').strip()
            if package_name:
                packages.append(package_name)
    return packages


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Collect Python package data for RAG")
    parser.add_argument("--rate-limit", type=float, default=0.01, help="Delay between requests (seconds)")
    parser.add_argument("--top", type=int, default=None, help="Collect top N packages from top-pypi-packages.csv")

    args = parser.parse_args()

    # --top 옵션 사용 시
    if args.top:
        top_file = "Data/Python/top-pypi-packages.csv"
        output_file = f"RAG/package_data_top{args.top}.jsonl"
        failed_file = f"RAG/failed_packages_top{args.top}.txt"

        # 상위 N개 패키지 로드
        package_names = load_top_packages(top_file, args.top)
        print(f"Loaded top {len(package_names)} packages from {top_file}")
    else:
        # 기존 방식
        input_file = "Data/Python/pypi_package_names.csv"
        output_file = "RAG/package_data.jsonl"
        failed_file = "RAG/failed_packages.txt"

        # 패키지 목록 로드
        package_names = load_package_list(input_file)
        print(f"Loaded {len(package_names)} unique packages from {input_file}")

    # 비동기 실행
    asyncio.run(collect_multiple_packages(
        package_names=package_names,
        output_file=output_file,
        failed_file=failed_file,
        libraries_io_key=None,
        rate_limit_delay=args.rate_limit
    ))
