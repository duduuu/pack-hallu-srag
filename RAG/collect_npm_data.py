"""
npm 패키지 정보 수집 스크립트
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
class NpmPackageData:
    """npm 패키지 정보 데이터 클래스"""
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
    main_exports: List[str]  # main exports, APIs

    # 의존성
    dependencies: List[str]
    dev_dependencies: List[str]
    peer_dependencies: List[str]

    # 인기도
    weekly_downloads: int
    github_stars: int


class NpmCollector:
    """npm registry API를 통한 패키지 정보 수집"""

    NPM_REGISTRY = "https://registry.npmjs.org/{package}"
    NPM_DOWNLOADS = "https://api.npmjs.org/downloads/point/last-week/{package}"

    def __init__(self):
        self.session: Optional[aiohttp.ClientSession] = None

    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()

    async def fetch_npm_data(self, package_name: str) -> Optional[Dict]:
        """npm registry에서 패키지 정보 가져오기"""
        url = self.NPM_REGISTRY.format(package=package_name)
        try:
            async with self.session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as response:
                if response.status == 200:
                    return await response.json()
                return None
        except Exception:
            return None

    async def fetch_npm_downloads(self, package_name: str) -> int:
        """npm API에서 주간 다운로드 수 가져오기"""
        url = self.NPM_DOWNLOADS.format(package=package_name)
        try:
            async with self.session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as response:
                if response.status == 404:
                    return 0
                if response.status == 200:
                    data = await response.json()
                    return data.get('downloads', 0)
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
        # Remove .git suffix if present
        repo = repo.replace('.git', '')

        api_url = f"https://api.github.com/repos/{owner}/{repo}"

        try:
            async with self.session.get(api_url, timeout=aiohttp.ClientTimeout(total=10)) as response:
                if response.status == 200:
                    data = await response.json()
                    return data.get('stargazers_count', 0)
                return 0
        except Exception:
            return 0

    def extract_code_examples(self, readme: str) -> List[str]:
        """README에서 JavaScript/TypeScript 코드 예제 추출"""
        if not readme:
            return []

        # JavaScript/TypeScript 코드 블록 찾기
        code_blocks = re.findall(r'```(?:javascript|js|typescript|ts)\n(.*?)```', readme, re.DOTALL | re.IGNORECASE)

        # 코드 블록이 없으면 일반 코드 블록 찾기
        if not code_blocks:
            code_blocks = re.findall(r'```\n(.*?)```', readme, re.DOTALL)

        examples = []
        for code in code_blocks:
            code = code.strip()
            if code and len(code) > 20:  # 최소 길이
                examples.append(code[:500])  # 최대 500자

        return examples[:3]  # 상위 3개만

    def extract_main_exports(self, readme: str, package_name: str) -> List[str]:
        """README에서 주요 export/함수/클래스 추출"""
        if not readme:
            return []

        exports = []

        # CommonJS/ES6 import 패턴
        import_patterns = [
            r'require\([\'"]' + re.escape(package_name) + r'[\'"]\)',
            r'from\s+[\'"]' + re.escape(package_name) + r'[\'"]',
            r'import\s+{([^}]+)}\s+from\s+[\'"]' + re.escape(package_name) + r'[\'"]',
            r'import\s+(\w+)\s+from\s+[\'"]' + re.escape(package_name) + r'[\'"]'
        ]

        for pattern in import_patterns:
            matches = re.finditer(pattern, readme, re.MULTILINE)
            for match in matches:
                if match.groups():
                    # Named imports
                    imports = match.group(1).split(',')
                    exports.extend([imp.strip() for imp in imports])

        # 함수/클래스 패턴 (백틱으로 감싸진 것)
        api_patterns = [
            r'`([a-zA-Z_$][a-zA-Z0-9_$]*)\([^)]*\)`',  # function calls
            r'`(class|const|let|var)\s+([A-Z][a-zA-Z0-9_$]*)`',  # classes/constants
        ]

        for pattern in api_patterns:
            matches = re.finditer(pattern, readme, re.MULTILINE)
            for match in matches:
                if len(match.groups()) > 1:
                    exports.append(match.group(2))
                else:
                    exports.append(match.group(1))

        # 중복 제거 및 유효성 필터
        exports = list(set([e.strip() for e in exports if e and len(e) > 1 and len(e) < 50]))
        return exports[:10]


    async def collect_package_data(self, package_name: str) -> Optional[NpmPackageData]:
        """패키지 전체 정보 수집"""
        # npm registry 기본 정보
        npm_data = await self.fetch_npm_data(package_name)
        if not npm_data:
            return None

        # 최신 버전 정보
        latest_version = npm_data.get('dist-tags', {}).get('latest', '')
        if not latest_version:
            return None

        versions = npm_data.get('versions', {})
        version_info = versions.get(latest_version, {})
        if not version_info:
            return None

        # 주간 다운로드 수
        weekly_downloads = await self.fetch_npm_downloads(package_name)

        # GitHub stars
        repository = version_info.get('repository', {})
        if isinstance(repository, dict):
            github_url = repository.get('url', '')
        elif isinstance(repository, str):
            github_url = repository
        else:
            github_url = ''

        github_stars = await self.fetch_github_stars(github_url) if github_url and 'github.com' in github_url else 0

        # Time 정보
        time_info = npm_data.get('time', {})
        release_date = time_info.get(latest_version, '')

        # README/설명
        readme = npm_data.get('readme', '') or ''
        description = version_info.get('description', '') or ''

        # 의존성
        dependencies = list(version_info.get('dependencies', {}).keys())
        dev_dependencies = list(version_info.get('devDependencies', {}).keys())
        peer_dependencies = list(version_info.get('peerDependencies', {}).keys())

        # Main exports 추출
        main_exports = self.extract_main_exports(readme, package_name)

        # Deprecated 체크
        deprecated_msg = npm_data.get('deprecated', '')
        deprecated = bool(deprecated_msg) or 'deprecated' in description.lower() or 'deprecated' in readme.lower()

        return NpmPackageData(
            name=package_name,
            version=latest_version,
            release_date=release_date,
            deprecated=deprecated,
            description=description,
            readme=readme[:2000],  # 처음 2000자만
            install_method=f"npm install {package_name}",
            main_exports=main_exports,
            dependencies=dependencies[:10],
            dev_dependencies=dev_dependencies[:5],
            peer_dependencies=peer_dependencies[:5],
            weekly_downloads=weekly_downloads,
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

        async with NpmCollector() as collector:
            for package_name in tqdm(remaining, desc="Collecting npm package data"):
                try:
                    data = await collector.collect_package_data(package_name)
                    if data:
                        # 즉시 JSONL 형식으로 저장
                        json.dump(asdict(data), f, ensure_ascii=False)
                        f.write('\n')
                        f.flush()  # 즉시 디스크에 쓰기
                        collected_count += 1
                    else:
                        # npm registry에서 찾지 못한 패키지
                        fail_f.write(f"{package_name}\n")
                        fail_f.flush()
                        failed_count += 1

                    # Rate limiting
                    await asyncio.sleep(rate_limit_delay)

                except Exception as e:
                    # 기타 에러 발생한 패키지
                    fail_f.write(f"{package_name}\n")
                    fail_f.flush()
                    failed_count += 1
                    continue

    print(f"\nCollection completed!")
    print(f"Newly collected: {collected_count}")
    print(f"Newly failed: {failed_count}")
    print(f"Total successful: {len(processed) + collected_count}")


async def main():
    """메인 실행 함수"""
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import Config
    import pandas as pd

    # 주간 다운로드 수 기준 상위 15,000개 패키지 선택
    # npm 패키지 목록에서 랜덤하게 선택하거나, 인기도 데이터가 있다면 그것을 사용
    npm_packages_file = Config.get_data_path('javascript') / 'npm_package_names.csv'

    print(f"Loading npm packages from {npm_packages_file}...")
    df = pd.read_csv(npm_packages_file, header=None, names=['package_name', 'registry'])

    # 상위 15,000개 선택 (실제로는 인기도 정렬이 필요하지만, 우선 처음 15,000개 사용)
    top_packages = df['package_name'].head(15000).tolist()

    print(f"Selected {len(top_packages)} packages for collection")

    output_file = "RAG/npm_package_data_top15000.jsonl"
    failed_file = "RAG/failed_npm_packages_top15000.txt"

    await collect_multiple_packages(
        package_names=top_packages,
        output_file=output_file,
        failed_file=failed_file,
        rate_limit_delay=0.3  # npm은 더 빠르게 요청 가능
    )


if __name__ == "__main__":
    asyncio.run(main())
