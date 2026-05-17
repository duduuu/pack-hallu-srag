#!/usr/bin/env python3
"""
PyPI Reference Data Collector for RAG-based Package Validation

Implements the schema and collection strategy outlined for Sufficient Context + RAG approach.
Based on official PyPI JSON API and Simple Repository API (PEP 503).
"""

import asyncio
import aiohttp
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, asdict
from urllib.parse import urljoin
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PackageMetadata:
    """Enhanced package metadata schema for rich RAG context"""
    # Core identification
    name: str  # Original name from PyPI
    normalized_name: str  # PEP 503 normalized
    official_url: str  # https://pypi.org/project/<normalized>/

    # Version information (essential for sufficient context)
    latest_version: str
    latest_release_date: str  # ISO format

    # Rich description content
    summary: str
    description: str  # Full description/README content
    requires_python: Optional[str]

    # Enhanced metadata for better RAG context
    project_urls: Dict[str, str]  # homepage, repository, documentation
    keywords: List[str]
    classifiers: List[str]  # Development Status, Topic, License, etc.
    license: Optional[str]
    author: Optional[str]
    maintainer: Optional[str]

    # Usage and dependency information
    dependencies: List[str]  # runtime dependencies
    optional_dependencies: Dict[str, List[str]]  # extras_require

    # Community and quality indicators
    download_count: Optional[int]  # if available
    github_stars: Optional[int]  # if repository is GitHub
    last_updated: str  # when was it last updated

    # Rich contextual text for RAG
    use_cases: List[str]  # extracted from description
    related_packages: List[str]  # similar or complementary packages

    # Snapshot metadata
    snapshot_date: str
    data_source: str = "pypi_json_api"


class PyPINormalizer:
    """PEP 503 compliant package name normalization"""

    @staticmethod
    def normalize_name(name: str) -> str:
        """
        PEP 503 normalization: convert to lowercase, replace [-_.] with -
        """
        return re.sub(r"[-_.]+", "-", name).lower()

    @staticmethod
    def get_official_url(normalized_name: str) -> str:
        """Generate official PyPI project URL"""
        return f"https://pypi.org/project/{normalized_name}/"


class PyPIAPIClient:
    """Async client for PyPI JSON API"""

    def __init__(self, session: aiohttp.ClientSession):
        self.session = session
        self.base_url = "https://pypi.org/pypi"

    async def get_package_info(self, package_name: str) -> Optional[Dict]:
        """Fetch package metadata from PyPI JSON API"""
        url = f"{self.base_url}/{package_name}/json"

        try:
            async with self.session.get(url) as response:
                if response.status == 200:
                    return await response.json()
                elif response.status == 404:
                    logger.warning(f"Package not found: {package_name}")
                    return None
                else:
                    logger.error(f"API error for {package_name}: {response.status}")
                    return None
        except Exception as e:
            logger.error(f"Request failed for {package_name}: {e}")
            return None

    async def get_simple_index(self) -> Optional[Set[str]]:
        """Fetch all package names from Simple Repository API"""
        url = "https://pypi.org/simple/"

        try:
            async with self.session.get(url) as response:
                if response.status == 200:
                    html = await response.text()
                    # Extract package names from Simple API HTML
                    packages = set()
                    for line in html.split('\n'):
                        if '<a href=' in line:
                            # Extract package name from href
                            match = re.search(r'<a href="([^"]+)"[^>]*>([^<]+)</a>', line)
                            if match:
                                packages.add(match.group(2).strip())
                    return packages
                else:
                    logger.error(f"Simple index fetch failed: {response.status}")
                    return None
        except Exception as e:
            logger.error(f"Simple index request failed: {e}")
            return None


class PackageProcessor:
    """Process raw PyPI data into normalized metadata"""

    def __init__(self, snapshot_date: str):
        self.snapshot_date = snapshot_date
        self.normalizer = PyPINormalizer()

    def process_package_data(self, raw_data: Dict) -> Optional[PackageMetadata]:
        """Convert raw PyPI JSON to enhanced PackageMetadata with rich context"""
        try:
            info = raw_data.get('info', {})
            releases = raw_data.get('releases', {})

            # Basic info
            name = info.get('name', '')
            if not name:
                return None

            normalized_name = self.normalizer.normalize_name(name)
            official_url = self.normalizer.get_official_url(normalized_name)

            # Find latest version and release date
            latest_version, latest_release_date = self._get_latest_release_info(releases)
            if not latest_version or not latest_release_date:
                logger.warning(f"No valid releases found for {name}")
                return None

            # Rich description content
            summary = info.get('summary', '').strip()[:500]
            description = self._extract_rich_description(info)
            requires_python = info.get('requires_python', '')

            # Enhanced metadata
            project_urls = info.get('project_urls') or {}
            keywords = self._extract_keywords(info.get('keywords', ''))
            classifiers = info.get('classifiers', [])
            license_info = info.get('license', '')
            author = info.get('author', '')
            maintainer = info.get('maintainer', '')

            # Dependencies
            dependencies = self._extract_dependencies(info)
            optional_dependencies = self._extract_optional_dependencies(info)

            # Community indicators
            download_count = None  # Could be fetched from separate API
            github_stars = self._extract_github_stars(project_urls)
            last_updated = latest_release_date

            # Rich contextual analysis
            use_cases = self._extract_use_cases(summary, description, classifiers)
            related_packages = self._extract_related_packages(description, dependencies)

            return PackageMetadata(
                name=name,
                normalized_name=normalized_name,
                official_url=official_url,
                latest_version=latest_version,
                latest_release_date=latest_release_date,
                summary=summary,
                description=description,
                requires_python=requires_python,
                project_urls=project_urls,
                keywords=keywords,
                classifiers=classifiers,
                license=license_info,
                author=author,
                maintainer=maintainer,
                dependencies=dependencies,
                optional_dependencies=optional_dependencies,
                download_count=download_count,
                github_stars=github_stars,
                last_updated=last_updated,
                use_cases=use_cases,
                related_packages=related_packages,
                snapshot_date=self.snapshot_date
            )

        except Exception as e:
            logger.error(f"Error processing package data: {e}")
            return None

    def _get_latest_release_info(self, releases: Dict) -> Tuple[Optional[str], Optional[str]]:
        """Extract latest version and release date from releases dict"""
        latest_date = None
        latest_version = None

        for version, release_files in releases.items():
            if not release_files:
                continue

            # Get the earliest upload date for this version
            version_dates = []
            for file_info in release_files:
                upload_time = file_info.get('upload_time_iso_8601')
                if upload_time:
                    try:
                        dt = datetime.fromisoformat(upload_time.replace('Z', '+00:00'))
                        version_dates.append(dt)
                    except ValueError:
                        continue

            if version_dates:
                version_date = min(version_dates)  # Earliest upload for this version
                if latest_date is None or version_date > latest_date:
                    latest_date = version_date
                    latest_version = version

        if latest_date and latest_version:
            return latest_version, latest_date.isoformat()

        return None, None

    def _extract_keywords(self, keywords_str: str) -> List[str]:
        """Extract and clean keywords"""
        if not keywords_str:
            return []

        # Split by common separators and clean
        keywords = []
        for kw in re.split(r'[,;\s]+', keywords_str):
            kw = kw.strip().lower()
            if kw and len(kw) > 1:
                keywords.append(kw)

        return keywords[:10]  # Limit to 10 keywords

    def _extract_rich_description(self, info: Dict) -> str:
        """Extract rich description content"""
        description = info.get('description', '') or ''

        # Clean and truncate description
        if len(description) > 2000:
            description = description[:2000] + "..."

        # Remove excessive whitespace
        description = re.sub(r'\s+', ' ', description).strip()

        return description

    def _extract_dependencies(self, info: Dict) -> List[str]:
        """Extract runtime dependencies"""
        requires_dist = info.get('requires_dist', []) or []
        dependencies = []

        for req in requires_dist:
            if req and not any(extra in req for extra in ['extra ==', 'extra==']):
                # Extract package name (before version specifiers)
                match = re.match(r'^([a-zA-Z0-9\-_.]+)', req)
                if match:
                    dependencies.append(match.group(1))

        return dependencies[:20]  # Limit to 20 deps

    def _extract_optional_dependencies(self, info: Dict) -> Dict[str, List[str]]:
        """Extract optional dependencies (extras)"""
        requires_dist = info.get('requires_dist', []) or []
        optional_deps = {}

        for req in requires_dist:
            if req and 'extra ==' in req:
                # Extract extra name and package
                extra_match = re.search(r'extra == ["\']([^"\']+)["\']', req)
                pkg_match = re.match(r'^([a-zA-Z0-9\-_.]+)', req)

                if extra_match and pkg_match:
                    extra_name = extra_match.group(1)
                    pkg_name = pkg_match.group(1)

                    if extra_name not in optional_deps:
                        optional_deps[extra_name] = []
                    optional_deps[extra_name].append(pkg_name)

        return optional_deps

    def _extract_github_stars(self, project_urls: Dict[str, str]) -> Optional[int]:
        """Extract GitHub stars if repository is GitHub"""
        # This would require GitHub API call - placeholder for now
        repo_url = project_urls.get('Repository', '') or project_urls.get('Source', '')
        if 'github.com' in repo_url:
            # In real implementation, make GitHub API call here
            return None  # Placeholder
        return None

    def _extract_use_cases(self, summary: str, description: str, classifiers: List[str]) -> List[str]:
        """Extract potential use cases from text and classifiers"""
        use_cases = []
        text = (summary + ' ' + description).lower()

        # Common patterns for use cases
        use_case_patterns = [
            r'for\s+([^.,\n]+)',
            r'used\s+to\s+([^.,\n]+)',
            r'helps?\s+([^.,\n]+)',
            r'enables?\s+([^.,\n]+)',
            r'provides?\s+([^.,\n]+)',
        ]

        for pattern in use_case_patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                if len(match.strip()) > 10 and len(match.strip()) < 100:
                    use_cases.append(match.strip())

        # Extract from classifiers
        topic_classifiers = [c for c in classifiers if c.startswith('Topic ::')]
        for classifier in topic_classifiers:
            topic = classifier.replace('Topic ::', '').strip()
            if topic:
                use_cases.append(f"Topic: {topic}")

        return use_cases[:10]  # Limit to 10 use cases

    def _extract_related_packages(self, description: str, dependencies: List[str]) -> List[str]:
        """Extract related or mentioned packages"""
        related = set()
        text = description.lower()

        # Add dependencies as related packages
        related.update(dependencies[:10])

        # Look for package mentions in description
        common_packages = [
            'numpy', 'pandas', 'scipy', 'matplotlib', 'seaborn', 'sklearn', 'tensorflow',
            'torch', 'pytorch', 'keras', 'flask', 'django', 'fastapi', 'requests',
            'urllib3', 'boto3', 'aws', 'azure', 'gcp', 'docker', 'kubernetes'
        ]

        for pkg in common_packages:
            if pkg in text and pkg not in related:
                related.add(pkg)

        return list(related)[:15]  # Limit to 15 related packages


class PyPIDataCollector:
    """Main collector class orchestrating the data collection process"""

    def __init__(self, output_dir: str = "./pypi_data", max_concurrent: int = 10, top_packages_csv: str = None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.max_concurrent = max_concurrent
        self.snapshot_date = datetime.now(timezone.utc).isoformat()

        # Path to top packages CSV file
        self.top_packages_csv = top_packages_csv

        # Initialize components
        self.processor = PackageProcessor(self.snapshot_date)

        # Setup database
        self.db_path = self.output_dir / "pypi_packages.db"
        self._init_database()

    def _init_database(self):
        """Initialize SQLite database for storing package metadata"""
        conn = sqlite3.connect(self.db_path)
        conn.execute('''
            CREATE TABLE IF NOT EXISTS packages (
                name TEXT,
                normalized_name TEXT PRIMARY KEY,
                official_url TEXT,
                latest_version TEXT,
                latest_release_date TEXT,
                summary TEXT,
                description TEXT,
                requires_python TEXT,
                project_urls TEXT,  -- JSON string
                keywords TEXT,      -- JSON string
                classifiers TEXT,   -- JSON string
                license TEXT,
                author TEXT,
                maintainer TEXT,
                dependencies TEXT,  -- JSON string
                optional_dependencies TEXT,  -- JSON string
                download_count INTEGER,
                github_stars INTEGER,
                last_updated TEXT,
                use_cases TEXT,     -- JSON string
                related_packages TEXT,  -- JSON string
                snapshot_date TEXT,
                data_source TEXT
            )
        ''')

        # Create indexes for efficient RAG retrieval
        conn.execute('CREATE INDEX IF NOT EXISTS idx_name ON packages(name)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_normalized ON packages(normalized_name)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_summary ON packages(summary)')

        conn.commit()
        conn.close()

    async def collect_top_packages(self, limit: int = 5000) -> int:
        """
        Collect metadata for top N packages from PyPI

        Args:
            limit: Maximum number of packages to collect

        Returns:
            Number of packages successfully collected
        """
        logger.info(f"Starting collection of top {limit} PyPI packages")

        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30),
            connector=aiohttp.TCPConnector(limit=100)
        ) as session:
            client = PyPIAPIClient(session)

            # Get package list (using a hardcoded list of popular packages for demo)
            # In practice, you'd use PyPI stats or download counts
            package_names = await self._get_popular_packages(client, limit)

            logger.info(f"Found {len(package_names)} packages to process")

            # Process packages in batches
            semaphore = asyncio.Semaphore(self.max_concurrent)
            tasks = [
                self._process_single_package(client, name, semaphore)
                for name in package_names
            ]

            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Count successes
            successful = sum(1 for r in results if isinstance(r, PackageMetadata))
            logger.info(f"Successfully collected {successful}/{len(package_names)} packages")

            return successful

    async def _get_popular_packages(self, client: PyPIAPIClient, limit: int) -> List[str]:
        """Get list of popular package names from top-pypi-packages.csv or fallback to sample"""

        # Try to use real top packages CSV first
        if self.top_packages_csv and Path(self.top_packages_csv).exists():
            try:
                import pandas as pd
                df = pd.read_csv(self.top_packages_csv)
                # Get top packages by download count
                top_packages = df.head(limit)['project'].tolist()
                logger.info(f"Loaded {len(top_packages)} packages from {self.top_packages_csv}")
                return top_packages
            except Exception as e:
                logger.warning(f"Failed to load top packages CSV: {e}, falling back to sample")

        # Fallback to sample packages for demo
        sample_packages = [
            "requests", "numpy", "pandas", "matplotlib", "scipy", "scikit-learn",
            "tensorflow", "torch", "flask", "django", "fastapi", "click",
            "pytest", "black", "flake8", "mypy", "jupyter", "ipython",
            "boto3", "redis", "psycopg2", "sqlalchemy", "alembic", "celery",
            "gunicorn", "uvicorn", "pydantic", "jinja2", "beautifulsoup4",
            "lxml", "pillow", "opencv-python", "seaborn", "plotly"
        ]

        logger.info(f"Using sample packages (no CSV provided), limited to {min(len(sample_packages), limit)}")
        return sample_packages[:limit]

    async def _process_single_package(
        self,
        client: PyPIAPIClient,
        package_name: str,
        semaphore: asyncio.Semaphore
    ) -> Optional[PackageMetadata]:
        """Process a single package with concurrency control"""
        async with semaphore:
            try:
                raw_data = await client.get_package_info(package_name)
                if not raw_data:
                    return None

                metadata = self.processor.process_package_data(raw_data)
                if metadata:
                    self._store_metadata(metadata)
                    logger.debug(f"Processed: {package_name}")

                return metadata

            except Exception as e:
                logger.error(f"Failed to process {package_name}: {e}")
                return None

    def _store_metadata(self, metadata: PackageMetadata):
        """Store enhanced package metadata in database"""
        conn = sqlite3.connect(self.db_path)

        data = asdict(metadata)
        # Convert lists and dicts to JSON strings
        data['project_urls'] = json.dumps(data['project_urls'])
        data['keywords'] = json.dumps(data['keywords'])
        data['classifiers'] = json.dumps(data['classifiers'])
        data['dependencies'] = json.dumps(data['dependencies'])
        data['optional_dependencies'] = json.dumps(data['optional_dependencies'])
        data['use_cases'] = json.dumps(data['use_cases'])
        data['related_packages'] = json.dumps(data['related_packages'])

        conn.execute('''
            INSERT OR REPLACE INTO packages VALUES (
                :name, :normalized_name, :official_url, :latest_version,
                :latest_release_date, :summary, :description, :requires_python,
                :project_urls, :keywords, :classifiers, :license, :author,
                :maintainer, :dependencies, :optional_dependencies,
                :download_count, :github_stars, :last_updated,
                :use_cases, :related_packages, :snapshot_date, :data_source
            )
        ''', data)

        conn.commit()
        conn.close()

    def export_for_rag(self, output_file: str = "rag_packages.jsonl"):
        """Export enhanced data in format suitable for RAG indexing with rich context"""
        output_path = self.output_dir / output_file

        conn = sqlite3.connect(self.db_path)
        cursor = conn.execute('''
            SELECT normalized_name, name, official_url, latest_version,
                   latest_release_date, summary, description, keywords,
                   classifiers, dependencies, use_cases, related_packages,
                   author, license
            FROM packages
            ORDER BY normalized_name
        ''')

        count = 0
        with open(output_path, 'w') as f:
            for row in cursor:
                # Parse JSON fields
                keywords = json.loads(row[7]) if row[7] else []
                classifiers = json.loads(row[8]) if row[8] else []
                dependencies = json.loads(row[9]) if row[9] else []
                use_cases = json.loads(row[10]) if row[10] else []
                related_packages = json.loads(row[11]) if row[11] else []

                # Create rich context suitable for RAG retrieval
                rag_doc = {
                    "package_name": row[1],  # original name
                    "normalized_name": row[0],
                    "official_url": row[2],
                    "latest_version": row[3],
                    "latest_release_date": row[4],
                    "description": row[5][:500] if row[5] else '',  # summary
                    "full_description": row[6][:1000] if row[6] else '',  # truncated full description
                    "keywords": keywords,
                    "classifiers": classifiers,
                    "dependencies": dependencies,
                    "use_cases": use_cases,
                    "related_packages": related_packages,
                    "author": row[12] if row[12] else '',
                    "license": row[13] if row[13] else '',
                    "text": f"Package {row[1]} (version {row[3]}, released {row[4][:10]}): {row[5] or ''}"
                }

                f.write(json.dumps(rag_doc) + '\n')
                count += 1

        conn.close()
        logger.info(f"Exported {count} packages to {output_path}")
        return count


async def main():
    """Main collection script"""
    collector = PyPIDataCollector()

    # Collect data
    collected = await collector.collect_top_packages(limit=50)  # Start small for testing

    # Export for RAG
    exported = collector.export_for_rag()

    print(f"Collection complete: {collected} packages collected, {exported} exported for RAG")


if __name__ == "__main__":
    asyncio.run(main())