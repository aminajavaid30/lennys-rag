"""Query expansion module for multi-faceted retrieval."""

from typing import List
import re
from config import Config


class QueryExpander:
    """Generates semantic variants of queries for improved retrieval."""

    # Mapping of query patterns to expansion strategies
    EXPANSION_PATTERNS = {
        r"what makes.*great.*\?": [
            "characteristics of {noun}",
            "qualities of {noun}",
            "{noun} skills and traits",
            "how to be a great {noun}",
            "{noun} best practices",
        ],
        r"how do.*\?": [
            "steps to {action}",
            "process for {action}",
            "strategies for {action}",
            "tips on {action}",
        ],
        r"why.*\?": [
            "importance of {noun}",
            "benefits of {noun}",
            "reasons for {noun}",
        ],
        r"should.*\?": [
            "pros and cons of {noun}",
            "when to {action}",
            "best practices for {noun}",
        ],
    }

    @staticmethod
    def extract_key_nouns(query: str) -> List[str]:
        """Extract key nouns from query."""
        # Simple extraction: remove common words
        stop_words = {
            "what", "how", "why", "when", "where", "which", "should",
            "do", "does", "is", "are", "the", "a", "an", "to", "for",
            "of", "and", "or", "in", "on", "at", "by", "with", "from"
        }
        
        words = query.lower().replace("?", "").split()
        nouns = [w for w in words if w not in stop_words and len(w) > 2]
        return nouns[:3]  # Return top 3 key terms

    @staticmethod
    def generate_synonyms(term: str) -> List[str]:
        """Generate semantic synonyms for a term."""
        # Build a synonym dictionary for common product/startup terms
        synonyms_map = {
            "product manager": ["PM", "product lead", "product owner"],
            "growth": ["scaling", "expansion", "user acquisition"],
            "strategy": ["plan", "approach", "direction"],
            "execution": ["implementation", "shipping", "delivery"],
            "team": ["organization", "people", "staff"],
            "startup": ["company", "venture", "business"],
            "founder": ["entrepreneur", "creator", "CEO"],
            "fundraising": ["capital raising", "funding", "investment"],
            "market": ["audience", "users", "customers"],
            "feature": ["capability", "functionality", "product offering"],
        }
        
        term_lower = term.lower()
        
        # Check if term has direct synonyms
        for key, values in synonyms_map.items():
            if key in term_lower or term_lower in key:
                return values
        
        # Return original term variations
        return [term, f"{term}s", f"the {term}"]

    @classmethod
    def expand_query(cls, query: str, num_variants: int = 4) -> List[str]:
        """Generate query variants for multi-faceted retrieval.
        
        Args:
            query: Original user query
            num_variants: Number of variants to generate (including original)
        
        Returns:
            List of query variants, with original first
        """
        variants = [query]  # Always include original
        
        if len(variants) >= num_variants:
            return variants[:num_variants]
        
        # Extract key terms
        key_terms = cls.extract_key_nouns(query)
        if not key_terms:
            return variants
        
        # Generate base variants by synonym substitution
        for term in key_terms:
            synonyms = cls.generate_synonyms(term)
            for synonym in synonyms[:2]:  # Use top 2 synonyms
                variant = query.replace(term, synonym)
                if variant not in variants and len(variants) < num_variants:
                    variants.append(variant)
        
        # Generate structural variants (different phrasings)
        structural_variants = [
            f"insights about {' '.join(key_terms)}",
            f"expert perspective on {' '.join(key_terms)}",
            f"discussion of {' '.join(key_terms)}",
            f"advice about {' '.join(key_terms)}",
        ]
        
        for variant in structural_variants:
            if variant not in variants and len(variants) < num_variants:
                variants.append(variant)
        
        return variants[:num_variants]


def format_query_variants_for_retrieval(query: str) -> dict:
    """Format expanded queries for retrieval with metadata.
    
    Returns dict with:
    - primary: original query
    - variants: list of alternative phrasings
    - expanded_terms: key terms being searched
    """
    expander = QueryExpander()
    variants = expander.expand_query(query, num_variants=4)
    key_terms = expander.extract_key_nouns(query)
    
    return {
        "primary": query,
        "variants": variants[1:],  # Exclude original
        "all_queries": variants,
        "key_terms": key_terms,
    }
