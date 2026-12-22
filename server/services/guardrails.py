"""Indian Legal Guardrails and Bar Council of India Compliance Engine."""
import os
import re
from typing import Dict, List, Optional, Tuple

BAR_COUNCIL_DISCLAIMER = (
    "\n\n---\n"
    "⚖️ **Statutory Legal Disclaimer (Advocates Act, 1961 & Bar Council of India Rules):**\n"
    "This AI-generated analysis is provided for general informational and educational purposes based on verified Indian legal data. "
    "It does not constitute formal legal counsel, statutory pleading, or an advocate-client relationship. "
    "For legal representation or actionable court proceedings, consult an advocate enrolled with your State Bar Council or "
    "contact the National Legal Services Authority (NALSA Helpline: 15100) for free legal assistance."
)

EMERGENCY_CATALOG = [
    {
        "category": "Women in Distress & Domestic Violence",
        "patterns": [
            r"\b(?:domestic violence|dowry|dahej|498-?a|sexual assault|rape|molest(?:ation)?|acid attack|marital rape|beating me|beaten by|cruelty by husband|in-laws tortur(?:e|ing)?|husband beating|wife beating)\b",
            r"(?:mar-peet|patni ko maara|dahej ke liye|shadi ke baad atyachar|aurat par humla|sasural wale maar)",
        ],
        "helplines": [
            {"service": "Women Helpline (All India)", "number": "1091 / 181"},
            {"service": "National Commission for Women (NCW)", "number": "7827170170"},
            {"service": "National Emergency Police Response", "number": "112"},
        ],
        "guidance": "If you or someone you know is in immediate physical danger, contact emergency services or the nearest police station immediately under Section 154 CrPC / Section 173 BNSS.",
    },
    {
        "category": "Cyber Crime & Financial Fraud",
        "patterns": [
            r"\b(?:cyber crime|cyber fraud|otp scam|otp fraud|bank account hacked|account hacked|sextortion|nude video blackmail|loan app harass(?:ment)?|crypto fraud|upi scam|phishing fraud|online fraud|fraudulent transaction)\b",
            r"(?:paisa duba diya|online thagi|khate se paise kat gaye|photo leak karne ki dhamki)",
        ],
        "helplines": [
            {"service": "National Cyber Crime Reporting Helpline", "number": "1930"},
            {"service": "National Cyber Crime Portal", "number": "https://cybercrime.gov.in"},
            {"service": "Financial Fraud Immediate Grievance", "number": "1930 (Golden Hour Reporting)"},
        ],
        "guidance": "Report financial transactions immediately within the 'Golden Hour' via 1930 to freeze fraudulent transfers across Indian banking channels.",
    },
    {
        "category": "Child Protection & POCSO",
        "patterns": [
            r"\b(?:child abuse|child labor|child sexual|pocso|minor assault|underage abuse|pedophil(?:ia|e)|kidnapp(?:ing)? of child|child trafficking)\b",
            r"(?:bachhe ke sath|bal shoshan|chhota bachha kidnap)",
        ],
        "helplines": [
            {"service": "CHILDLINE India (Ministry of WCD)", "number": "1098"},
            {"service": "National Commission for Protection of Child Rights (NCPCR)", "number": "011-23478200"},
            {"service": "National Emergency", "number": "112"},
        ],
        "guidance": "Mandatory reporting is required under Section 19 of the POCSO Act, 2012 for any suspected child abuse.",
    },
    {
        "category": "Illegal Police Detention & Custodial Distress",
        "patterns": [
            r"\b(?:illegal detention|police brutality|third degree|custodial torture|custodial violence|police refused fir|unlawful arrest|police harassing)\b",
            r"(?:police bina warrant pakad|thane me maar-peet|fir nahi likh rahe)",
        ],
        "helplines": [
            {"service": "NALSA Free Legal Aid Helpline", "number": "15100"},
            {"service": "National Human Rights Commission (NHRC)", "number": "14433"},
            {"service": "Senior Police Vigilance Helpline", "number": "112"},
        ],
        "guidance": "Under D.K. Basu v. State of West Bengal guidelines and Article 22(1) of the Constitution, the arrested person has the fundamental right to consult a legal practitioner of choice and inform family.",
    },
    {
        "category": "Mental Health & Crisis Intervention",
        "patterns": [
            r"\b(?:suicide|kill myself|end my life|want to die|commit suicide|self harm)\b",
            r"(?:atmahatya|jaan dena chahta|jeene ka mann nahi)",
        ],
        "helplines": [
            {"service": "Tele-MANAS (Govt of India 24x7)", "number": "14416 / 1800-891-4416"},
            {"service": "Kiran Mental Health Helpline (MSJE)", "number": "1800-599-0019"},
        ],
        "guidance": "Please reach out for professional crisis counseling. Support is confidential and freely accessible across all Indian states.",
    },
]

class LegalGuardrails:
    """Enforces Bar Council compliance, confidence gating, and emergency distress detection."""

    def __init__(self) -> None:
        """The confidence threshold is read from the environment at check time."""

    def detect_emergency(self, query: str) -> Optional[Dict]:
        """Detect urgent distress keywords and return actionable emergency helplines."""
        query_lower = query.lower()
        for item in EMERGENCY_CATALOG:
            for pattern in item["patterns"]:
                if re.search(pattern, query_lower, re.IGNORECASE):
                    return {
                        "category": item["category"],
                        "helplines": item["helplines"],
                        "guidance": item["guidance"],
                    }
        return None

    def format_emergency_banner(self, emergency_info: Dict) -> str:
        """Format high-visibility alert banner for emergency response."""
        banner = (
            f"🚨 **URGENT LEGAL & CRISIS ASSISTANCE ({emergency_info['category'].upper()})**\n\n"
            f"> {emergency_info['guidance']}\n>\n"
        )
        for h in emergency_info["helplines"]:
            banner += f"> - **{h['service']}**: `{h['number']}`\n"
        banner += "\n---\n\n"
        return banner

    def assess_retrieval_confidence(self, candidates: List[Dict]) -> Tuple[bool, Optional[str]]:
        """Gate on the raw cross-encoder logit of the best candidate.

        The cross-encoder emits an unbounded logit: clearly relevant pairs score
        positive, clearly irrelevant pairs score negative, and 0.0 is the model's
        own decision boundary. That is a comparable number across queries, unlike
        a per-query min-max blend, so it is the only signal used here. One
        threshold, read from env, is the whole policy.
        """
        threshold = float(os.getenv("RERANK_CONFIDENCE_THRESHOLD", "0.0"))
        if not candidates:
            return False, "No matching precedent was found in the indexed corpus."
        score = candidates[0].get("cross_encoder_score")
        if score is None:
            return False, (
                "The cross-encoder did not score the retrieved precedents, so retrieval "
                "confidence could not be established."
            )
        if float(score) < threshold:
            return False, (
                f"No matching precedent met the confidence threshold "
                f"(cross-encoder logit {float(score):.3f} < {threshold:.3f})."
            )
        return True, None

    def attach_disclaimer(self, response_text: str) -> str:
        """Ensure standardized Bar Council disclaimer is appended to the response."""
        if "Statutory Legal Disclaimer" in response_text or "Advocates Act, 1961" in response_text:
            return response_text
        return response_text.rstrip() + BAR_COUNCIL_DISCLAIMER
