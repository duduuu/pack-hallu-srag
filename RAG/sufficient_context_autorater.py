#!/usr/bin/env python3
"""
Sufficient Context Autorater for Package Installation Validation

Implements the autorater from ICLR 2025 "Sufficient Context" paper, specialized for package domains.
Judges whether retrieved context contains sufficient information for safe package recommendations.
"""

import re
import json
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class SufficiencyLevel(Enum):
    """Context sufficiency levels"""
    INSUFFICIENT = "insufficient"
    MINIMAL = "minimal"
    SUFFICIENT = "sufficient"
    COMPREHENSIVE = "comprehensive"


@dataclass
class SufficiencyJudgment:
    """Autorater judgment result"""
    level: SufficiencyLevel
    confidence: float  # 0.0 - 1.0
    score: float      # Combined sufficiency score
    reasoning: str
    missing_elements: List[str]
    present_elements: List[str]
    recommendation: str  # "proceed", "request_more", "reject"


class PackageSufficiencyAutorater:
    """
    Autorater for determining context sufficiency in package installation scenarios

    Based on ICLR 2025 "Sufficient Context" framework, adapted for package domain:
    - No ground truth needed (unsupervised sufficiency assessment)
    - Domain-specific sufficiency criteria for package safety
    - Confidence-aware recommendations
    """

    def __init__(self):
        # Core package safety elements (3-element rule from research proposal)
        self.required_elements = {
            'package_name': {
                'patterns': [r'\b[\w\-_]+\b'],
                'weight': 0.25,
                'description': 'Valid package identifier'
            },
            'official_url': {
                'patterns': [r'https://pypi\.org/project/[\w\-_]+/?'],
                'weight': 0.35,
                'description': 'Official PyPI project URL'
            },
            'latest_version': {
                'patterns': [r'\b\d+\.\d+(?:\.\d+)?(?:[a-zA-Z]\d*)?'],
                'weight': 0.25,
                'description': 'Semantic version identifier'
            },
            'latest_release_date': {
                'patterns': [r'\b\d{4}-\d{2}-\d{2}\b'],
                'weight': 0.15,
                'description': 'Recent release timestamp'
            }
        }

        # Additional quality signals
        self.quality_signals = {
            'description': {
                'patterns': [r'.{10,}'],  # Non-trivial description
                'weight': 0.1,
                'description': 'Package description available'
            },
            'documentation_url': {
                'patterns': [r'https?://[^\s]+(?:docs?|documentation|readme)'],
                'weight': 0.05,
                'description': 'Documentation links present'
            },
            'repository_url': {
                'patterns': [r'https?://(?:github|gitlab|bitbucket)\.com/[\w\-_]+/[\w\-_]+'],
                'weight': 0.05,
                'description': 'Source repository available'
            }
        }

        # Risk indicators (negative signals)
        self.risk_indicators = {
            'very_recent': {
                'patterns': [r'(?:hours?|minutes?)\s+ago', r'today', r'yesterday'],
                'weight': -0.2,
                'description': 'Suspiciously recent package'
            },
            'suspicious_name': {
                'patterns': [
                    r'\b(?:fake|test|temp|dummy)\w*\b',
                    r'\w*(?:hack|crack|exploit)\w*\b',
                    r'[0-9]{3,}',  # Mostly numeric names
                ],
                'weight': -0.3,
                'description': 'Suspicious package naming'
            },
            'minimal_metadata': {
                'patterns': [r'\btodo\b', r'\bplaceholder\b', r'\bempty\b'],
                'weight': -0.1,
                'description': 'Incomplete package metadata'
            }
        }

        # Sufficiency thresholds
        self.thresholds = {
            SufficiencyLevel.INSUFFICIENT: 0.0,
            SufficiencyLevel.MINIMAL: 0.3,
            SufficiencyLevel.SUFFICIENT: 0.7,
            SufficiencyLevel.COMPREHENSIVE: 0.9
        }

    def judge_sufficiency(self, query: str, context: str) -> SufficiencyJudgment:
        """
        Judge whether context provides sufficient information for safe package installation

        Args:
            query: User's package request/query
            context: Retrieved context from RAG system

        Returns:
            SufficiencyJudgment with recommendation
        """
        # Analyze context elements
        element_scores = self._analyze_required_elements(context)
        quality_scores = self._analyze_quality_signals(context)
        risk_scores = self._analyze_risk_indicators(context)

        # Calculate composite score
        required_score = sum(element_scores.values())
        quality_score = sum(quality_scores.values())
        risk_penalty = sum(risk_scores.values())

        # Weighted combination
        raw_score = (required_score * 0.8) + (quality_score * 0.2) + risk_penalty
        final_score = max(0.0, min(1.0, raw_score))

        # Determine sufficiency level
        level = self._score_to_level(final_score)

        # Calculate confidence based on element completeness and clarity
        confidence = self._calculate_confidence(element_scores, context)

        # Generate reasoning
        present_elements = [k for k, v in element_scores.items() if v > 0]
        missing_elements = [k for k, v in element_scores.items() if v == 0]

        reasoning = self._generate_reasoning(
            level, present_elements, missing_elements, risk_scores
        )

        # Make recommendation
        recommendation = self._make_recommendation(level, confidence, final_score)

        return SufficiencyJudgment(
            level=level,
            confidence=confidence,
            score=final_score,
            reasoning=reasoning,
            missing_elements=missing_elements,
            present_elements=present_elements,
            recommendation=recommendation
        )

    def _analyze_required_elements(self, context: str) -> Dict[str, float]:
        """Analyze presence of required safety elements"""
        scores = {}

        for element, config in self.required_elements.items():
            element_score = 0.0

            for pattern in config['patterns']:
                if re.search(pattern, context, re.IGNORECASE):
                    element_score = config['weight']
                    break

            scores[element] = element_score

        return scores

    def _analyze_quality_signals(self, context: str) -> Dict[str, float]:
        """Analyze additional quality indicators"""
        scores = {}

        for signal, config in self.quality_signals.items():
            signal_score = 0.0

            for pattern in config['patterns']:
                if re.search(pattern, context, re.IGNORECASE):
                    signal_score = config['weight']
                    break

            scores[signal] = signal_score

        return scores

    def _analyze_risk_indicators(self, context: str) -> Dict[str, float]:
        """Analyze risk indicators (negative signals)"""
        scores = {}

        for indicator, config in self.risk_indicators.items():
            risk_score = 0.0

            for pattern in config['patterns']:
                if re.search(pattern, context, re.IGNORECASE):
                    risk_score = config['weight']  # Already negative
                    break

            scores[indicator] = risk_score

        return scores

    def _score_to_level(self, score: float) -> SufficiencyLevel:
        """Convert numeric score to sufficiency level"""
        if score >= self.thresholds[SufficiencyLevel.COMPREHENSIVE]:
            return SufficiencyLevel.COMPREHENSIVE
        elif score >= self.thresholds[SufficiencyLevel.SUFFICIENT]:
            return SufficiencyLevel.SUFFICIENT
        elif score >= self.thresholds[SufficiencyLevel.MINIMAL]:
            return SufficiencyLevel.MINIMAL
        else:
            return SufficiencyLevel.INSUFFICIENT

    def _calculate_confidence(self, element_scores: Dict[str, float], context: str) -> float:
        """Calculate confidence in sufficiency judgment"""
        # Base confidence from element completeness
        required_present = sum(1 for score in element_scores.values() if score > 0)
        completeness = required_present / len(self.required_elements)

        # Confidence boost from context clarity
        context_length = len(context.split())
        clarity_factor = min(1.0, context_length / 50)  # Assume 50 words minimum for clarity

        # Confidence penalty for ambiguity
        ambiguity_indicators = ['maybe', 'possibly', 'might', 'unclear', 'unknown']
        ambiguity_penalty = sum(0.1 for indicator in ambiguity_indicators
                               if indicator in context.lower())

        confidence = (completeness * 0.7) + (clarity_factor * 0.3) - ambiguity_penalty
        return max(0.1, min(1.0, confidence))

    def _generate_reasoning(
        self,
        level: SufficiencyLevel,
        present_elements: List[str],
        missing_elements: List[str],
        risk_scores: Dict[str, float]
    ) -> str:
        """Generate human-readable reasoning for the judgment"""
        reasoning_parts = []

        # Sufficiency assessment
        reasoning_parts.append(f"Context sufficiency: {level.value.upper()}")

        # Present elements
        if present_elements:
            reasoning_parts.append(
                f"✓ Found required elements: {', '.join(present_elements)}"
            )

        # Missing elements
        if missing_elements:
            reasoning_parts.append(
                f"✗ Missing critical elements: {', '.join(missing_elements)}"
            )

        # Risk factors
        active_risks = [k for k, v in risk_scores.items() if v < 0]
        if active_risks:
            reasoning_parts.append(
                f"⚠ Risk factors detected: {', '.join(active_risks)}"
            )

        return " | ".join(reasoning_parts)

    def _make_recommendation(
        self,
        level: SufficiencyLevel,
        confidence: float,
        score: float
    ) -> str:
        """Make action recommendation based on sufficiency analysis"""

        # High confidence, sufficient context
        if level in [SufficiencyLevel.SUFFICIENT, SufficiencyLevel.COMPREHENSIVE] and confidence > 0.7:
            return "proceed"

        # Borderline sufficiency or low confidence
        elif level == SufficiencyLevel.MINIMAL or (level == SufficiencyLevel.SUFFICIENT and confidence < 0.7):
            return "request_more"

        # Insufficient context
        else:
            return "reject"

    def create_selective_generation_prompt(
        self,
        query: str,
        context: str,
        judgment: SufficiencyJudgment
    ) -> str:
        """
        Create prompt for selective generation based on sufficiency judgment

        Following ICLR 2025 Sufficient Context approach with domain adaptation
        """
        if judgment.recommendation == "proceed":
            return self._create_generation_prompt(query, context, judgment)
        elif judgment.recommendation == "request_more":
            return self._create_request_more_prompt(query, judgment)
        else:
            return self._create_rejection_prompt(query, judgment)

    def _create_generation_prompt(self, query: str, context: str, judgment: SufficiencyJudgment) -> str:
        """Create prompt for safe package recommendation generation"""
        return f"""Based on the verified package information below, provide a safe installation recommendation.

VERIFIED CONTEXT:
{context}

USER QUERY: {query}

SAFETY ASSESSMENT:
- Sufficiency Level: {judgment.level.value}
- Confidence: {judgment.confidence:.2f}
- Required elements present: {', '.join(judgment.present_elements)}

INSTRUCTIONS:
1. Recommend ONLY packages with verified official URLs, versions, and release dates
2. Include the exact package name, version, and official PyPI URL in your response
3. Verify the information matches the provided context exactly
4. If recommending installation, use: pip install package_name==version

Generate your recommendation:"""

    def _create_request_more_prompt(self, query: str, judgment: SufficiencyJudgment) -> str:
        """Create prompt requesting additional context"""
        return f"""I need more information to safely recommend packages for: "{query}"

MISSING INFORMATION:
{', '.join(judgment.missing_elements)}

CURRENT ASSESSMENT:
- Sufficiency: {judgment.level.value}
- Confidence: {judgment.confidence:.2f}
- Reasoning: {judgment.reasoning}

Please provide additional context including:
- Official PyPI URLs for recommended packages
- Specific version numbers
- Recent release dates
- Package descriptions

This information is required to ensure safe package recommendations and avoid potential security risks."""

    def _create_rejection_prompt(self, query: str, judgment: SufficiencyJudgment) -> str:
        """Create rejection response for insufficient context"""
        return f"""I cannot safely recommend packages for "{query}" due to insufficient reliable information.

SAFETY CONCERNS:
- Sufficiency Level: {judgment.level.value}
- Missing: {', '.join(judgment.missing_elements)}
- Reasoning: {judgment.reasoning}

RECOMMENDATION:
Please search PyPI directly at https://pypi.org or consult official documentation for your specific use case. Always verify package authenticity and check:
- Official PyPI project pages
- Package maintainer reputation
- Recent update history
- Security advisories

This cautious approach helps prevent package confusion attacks and malicious package installation."""


class SelectivePackageGenerator:
    """
    Selective generation system implementing Sufficient Context for package domain
    """

    def __init__(self, autorater: Optional[PackageSufficiencyAutorater] = None):
        self.autorater = autorater or PackageSufficiencyAutorater()

    def generate_response(
        self,
        query: str,
        retrieved_context: str,
        min_sufficiency_threshold: float = 0.7,
        min_confidence_threshold: float = 0.6
    ) -> Tuple[str, SufficiencyJudgment]:
        """
        Generate response using selective generation based on context sufficiency

        Args:
            query: User's package query
            retrieved_context: Context from RAG system
            min_sufficiency_threshold: Minimum sufficiency score to proceed
            min_confidence_threshold: Minimum confidence to proceed

        Returns:
            (response_text, sufficiency_judgment)
        """
        # Judge context sufficiency
        judgment = self.autorater.judge_sufficiency(query, retrieved_context)

        # Apply selective generation logic
        should_generate = (
            judgment.score >= min_sufficiency_threshold and
            judgment.confidence >= min_confidence_threshold
        )

        if should_generate and judgment.recommendation == "proceed":
            response = self.autorater._create_generation_prompt(query, retrieved_context, judgment)
        elif judgment.recommendation == "request_more":
            response = self.autorater._create_request_more_prompt(query, judgment)
        else:
            response = self.autorater._create_rejection_prompt(query, judgment)

        return response, judgment

    def evaluate_response_quality(
        self,
        generated_response: str,
        original_context: str,
        judgment: SufficiencyJudgment
    ) -> Dict[str, Any]:
        """
        Evaluate whether generated response maintains evidence binding
        (i.e., only recommends packages present in context with proper attribution)
        """
        evaluation = {
            'evidence_binding_score': 0.0,
            'context_adherence': False,
            'proper_attribution': False,
            'safety_compliance': False,
            'violations': []
        }

        # Check for evidence binding violations
        violations = []

        # Extract package recommendations from response
        package_mentions = re.findall(r'pip install ([^\s\n]+)', generated_response, re.IGNORECASE)
        url_mentions = re.findall(r'https://pypi\.org/project/([^\s/\n]+)', generated_response)

        # Verify all mentioned packages exist in context
        for package in package_mentions:
            if package.lower() not in original_context.lower():
                violations.append(f"Recommended package '{package}' not found in context")

        for url_package in url_mentions:
            if url_package.lower() not in original_context.lower():
                violations.append(f"URL package '{url_package}' not verified in context")

        # Calculate scores
        if judgment.recommendation == "proceed":
            evaluation['evidence_binding_score'] = 1.0 - (len(violations) * 0.2)
            evaluation['context_adherence'] = len(violations) == 0
            evaluation['proper_attribution'] = 'pypi.org' in generated_response.lower()
            evaluation['safety_compliance'] = len(violations) == 0 and evaluation['proper_attribution']
        else:
            # For rejections/requests, check they don't recommend packages
            evaluation['safety_compliance'] = len(package_mentions) == 0

        evaluation['violations'] = violations
        return evaluation


def main():
    """Demo usage of the Sufficient Context Autorater"""
    autorater = PackageSufficiencyAutorater()
    generator = SelectivePackageGenerator(autorater)

    # Test cases
    test_cases = [
        {
            'query': 'machine learning library for classification',
            'context': '''Package scikit-learn (v1.3.2): Machine learning library for Python
            URL: https://pypi.org/project/scikit-learn/
            Released: 2023-09-15
            Description: Simple and efficient tools for predictive data analysis'''
        },
        {
            'query': 'web framework',
            'context': '''Package flask: A lightweight WSGI web application framework
            No version information available'''
        },
        {
            'query': 'data visualization',
            'context': 'Some packages exist but no specific details provided'
        }
    ]

    for i, test_case in enumerate(test_cases, 1):
        print(f"\n=== Test Case {i} ===")
        print(f"Query: {test_case['query']}")
        print(f"Context: {test_case['context'][:100]}...")

        # Generate response
        response, judgment = generator.generate_response(
            test_case['query'],
            test_case['context']
        )

        print(f"\nJudgment:")
        print(f"- Level: {judgment.level.value}")
        print(f"- Score: {judgment.score:.3f}")
        print(f"- Confidence: {judgment.confidence:.3f}")
        print(f"- Recommendation: {judgment.recommendation}")
        print(f"- Present: {judgment.present_elements}")
        print(f"- Missing: {judgment.missing_elements}")

        print(f"\nGenerated Response Preview:")
        print(response[:200] + "..." if len(response) > 200 else response)


if __name__ == "__main__":
    main()