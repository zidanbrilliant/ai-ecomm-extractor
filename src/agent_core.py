import json
import re
import os
import sys
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from loguru import logger

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
try:
    from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL
except ImportError:
    OLLAMA_BASE_URL = "http://localhost:11434"
    OLLAMA_MODEL = "llama3.1"

class ProductAgent:
    def __init__(self):
        logger.info(f"🤖 Initializing FMCG Agent with Model: {OLLAMA_MODEL}")
        
        self.llm = ChatOllama(
            base_url=OLLAMA_BASE_URL,
            model=OLLAMA_MODEL,
            temperature=0.0,
            format="json", # Force JSON Mode
            keep_alive="5m"
        )
        
        self.chain = self._build_chain()

    def _build_chain(self):
        valid_categories = """
ADULT DIAPERS, BABY DIAPERS, BLEACHES, CARBONATED SOFT DRINK, COFFEE, 
COFFEE READY TO DRINK, COSMETICS, DETERGENT, FABRIC CONDITIONER, FACE MASK, 
FACE POWDER, FLAVOURED WATER, FOUNDATION, HAIR CONDITIONING, ISOTONIC DRINK, 
JUICE, LIQUID MILK, MINERAL WATER, NON POWDER DETERGENT, POWDER MILK, 
SHAMPOO, SKINCARE, TEA-RTD, TOILET SOAP, TOOTHBRUSH, TOOTHPASTE, VITAMIN
"""

        # PERHATIKAN: Bagian JSON FORMAT menggunakan {{{{ dan }}}}
        # Ini agar f-string Python mengubahnya jadi {{ dan }},
        # lalu LangChain mengubahnya jadi { dan } (Literal).
        
        system_prompt = f"""You are an expert FMCG Data Analyst. 
Task: Extract BRAND, CATEGORY, and MANUFACTURER from the product description.

VALID CATEGORIES (CHOOSE ONE):
{valid_categories}

*** REFERENCE DATABASE (GOLDEN STANDARD) ***
If you see a brand in the description that matches the list below, YOU MUST USE THE PROVIDED CATEGORY AND MANUFACTURER.
Reference Data:
[{{candidate_context}}]

RULES:
1. **REFERENCE CHECK**: Check the Reference Data. 
    - IF the Brand matches AND the Category makes sense with the description, USE IT.
    - IF the Reference Category contradicts the description (e.g., desc says "Lipstick" but Ref says "Toilet Soap"), **IGNORE THE REFERENCE CATEGORY** and determine the category yourself based on the description.
2. **IGNORE NOISE**: "Murah", "Viral", "Original", "Promo", "Grosir", "Asli" are NOT brands.
3. **OUTPUT FORMAT**: Return ONLY valid JSON..

JSON FORMAT:
{{{{
    "brand": "BRAND NAME",
    "category": "CATEGORY NAME",
    "manufacturer": "MANUFACTURER NAME",
    "confidence_score": 0.95,
    "reasoning": "Explain why you chose this."
}}}}

Input User: {{product_description}}
"""
        prompt = ChatPromptTemplate.from_template(system_prompt)
        return prompt | self.llm | StrOutputParser()

    def extract_json_from_text(self, text):
        try:
            # 1. Bersihkan markdown
            clean_text = re.sub(r'```json\s*|\s*```', '', text).strip()
            # 2. Ambil JSON object pertama
            match = re.search(r'\{.*\}', clean_text, re.DOTALL)
            if match:
                return json.loads(match.group(0))
            return json.loads(clean_text)
        except Exception:
            return None

    def process_product(self, description, retrieved_context, candidate_context=None):
        try:
            # Format context string
            context_str = ", ".join(candidate_context) if candidate_context else "NONE"
            
            raw_response = self.chain.invoke({
                "candidate_context": context_str,
                "product_description": description
            })

            parsed_data = self.extract_json_from_text(raw_response)

            if parsed_data:
                # Normalisasi Uppercase
                for key in ['brand', 'category', 'manufacturer']:
                    if parsed_data.get(key):
                        parsed_data[key] = str(parsed_data[key]).upper()
                return parsed_data
            else:
                logger.warning(f"⚠️ JSON Parse Error for: {description[:30]}...")
                return self._get_fallback_response("JSON_PARSE_ERROR")

        except Exception as e:
            # logger.error(f"Error: {e}") # Debug only
            return self._get_fallback_response(str(e))

    def _get_fallback_response(self, reason):
        return {
            "brand": "UNKNOWN",
            "category": "UNKNOWN",
            "manufacturer": "UNKNOWN",
            "confidence_score": 0.0,
            "reasoning": f"Error: {reason}"
        }