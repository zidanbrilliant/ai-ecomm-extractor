import pandas as pd
import os
import sys
import glob
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from loguru import logger

# --- FIX IMPORT PATH ---
FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.config import RAW_DIR, INTERIM_DIR, OUTPUT_DIR, PROCESSED_DIR
from src.rag_engine import RAGProvider
from src.agent_core import ProductAgent

class BatchProcessor:
    def __init__(self, input_file, description_col='product_name', batch_size=100, max_workers=4):
        self.input_file = input_file
        self.desc_col = description_col
        self.batch_size = batch_size
        self.max_workers = max_workers
        
        logger.info("⚙️ Initializing RAG & AI Agent...")
        self.rag = RAGProvider(reset_db=False)
        self.agent = ProductAgent()
        self.brand_ref_map = self._load_brand_reference_map()

    def _load_brand_reference_map(self):
        ref_path = os.path.join(PROCESSED_DIR, 'clean_brands_lookup.csv')
        ref_map = {}
        if os.path.exists(ref_path):
            df = pd.read_csv(ref_path)
            if 'BRAND' in df.columns and 'CATEGORY' in df.columns:
                for _, row in df.iterrows():
                    brand = str(row['BRAND']).upper().strip()
                    ref_map[brand] = {
                        'brand': brand,
                        'category': row['CATEGORY'],
                        'manufacturer': row['MANUFACTURER'],
                        'confidence_score': 1.0, 
                        'reasoning': 'EXACT_MATCH_DATABASE'
                    }
            logger.info(f"✅ Loaded {len(ref_map)} brands for Lookup.")
        else:
            logger.warning(f"⚠️ Reference file not found: {ref_path}")
        return ref_map

    def process_single_row(self, row):
        try:
            desc = str(row.get(self.desc_col, ''))
            # Cleaning dasar
            if not desc or desc.lower() == 'nan' or desc.strip() == '':
                return {**row, 'extracted_brand': None, 'error': 'Empty Description'}

            # --- STEP 1: FIND POTENTIAL BRANDS (Heuristic) ---
            potential_brands = self.rag.find_potential_brands(desc)
            
            # --- LOGIC BARU: PREPARE RICH CONTEXT ---
            # Kita siapkan "Contekan Lengkap" untuk AI
            advisor_hints = []
            
            if potential_brands:
                for brand in potential_brands:
                    if len(brand) < 3: continue # Skip brand kependekan
                    
                    if brand in self.brand_ref_map:
                        ref = self.brand_ref_map[brand]
                        # Format: "HANASUI [Cat: COSMETICS, Mfg: PT EKA JAYA]"
                        hint = f"{brand} [Cat: {ref['category']}, Mfg: {ref['manufacturer']}]"
                        advisor_hints.append(hint)
                    else:
                        # Jika brand terdeteksi tapi detailnya ga ada (jarang terjadi)
                        advisor_hints.append(f"{brand} [Unknown Details]")
            
            # --- STEP 2: CALL AI WITH RICH CONTEXT ---
            # Retrieve Context Definition (RAG)
            rag_context = self.rag.get_relevant_context(desc)
            
            # Call LLM dengan "Saran Lengkap"
            llm_result = self.agent.process_product(
                description=desc, 
                retrieved_context=rag_context,
                candidate_context=advisor_hints # <-- PASSING FULL DATA
            )
            
            return {
                **row,
                'extracted_brand': llm_result.get('brand'),
                'extracted_category': llm_result.get('category'),
                'extracted_manufacturer': llm_result.get('manufacturer'),
                'confidence_score': llm_result.get('confidence_score'),
                'reasoning': llm_result.get('reasoning'), # <-- PENTING UTK DEBUG
                'method': 'AI_AGENT_VERIFIED'
            }

        except Exception as e:
            return {**row, 'error': str(e)}

    def run_pipeline(self):
        os.makedirs(INTERIM_DIR, exist_ok=True)
        # Cek checkpoint
        existing_parts = glob.glob(os.path.join(INTERIM_DIR, "batch_part_*.csv"))
        processed_chunks = len(existing_parts)
        
        start_chunk_idx = processed_chunks
        logger.info(f"🚀 Pipeline starting/resuming from chunk {start_chunk_idx}...")

        try:
            chunk_iterator = pd.read_csv(self.input_file, chunksize=self.batch_size)
        except FileNotFoundError:
            logger.error(f"❌ Input file not found: {self.input_file}")
            return
        
        total_processed = 0
        
        for i, chunk_df in enumerate(chunk_iterator):
            if i < start_chunk_idx:
                continue

            current_batch_file = os.path.join(INTERIM_DIR, f"batch_part_{i:05d}.csv")
            logger.info(f"📦 Processing Batch {i} ({len(chunk_df)} rows)...")
            
            rows_to_process = chunk_df.to_dict('records')
            processed_rows = []

            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                future_to_row = {executor.submit(self.process_single_row, row): row for row in rows_to_process}
                
                for future in tqdm(as_completed(future_to_row), total=len(rows_to_process), desc=f"Batch {i}", unit="row"):
                    try:
                        result = future.result()
                        processed_rows.append(result)
                    except Exception as exc:
                        logger.error(f"Batch worker failed: {exc}")

            if processed_rows:
                result_df = pd.DataFrame(processed_rows)
                result_df.to_csv(current_batch_file, index=False)
                total_processed += len(result_df)
            
            del chunk_df, rows_to_process
            
        logger.success(f"🏁 Pipeline Finished! Processed {total_processed} new rows.")
        self.merge_outputs()

    def merge_outputs(self):
        logger.info("🔄 Merging all batch files...")
        all_files = sorted(glob.glob(os.path.join(INTERIM_DIR, "batch_part_*.csv")))
        
        if not all_files:
            logger.warning("No batch files found to merge.")
            return

        combined_csv = pd.concat([pd.read_csv(f) for f in all_files])
        final_path = os.path.join(OUTPUT_DIR, 'final_enriched_products.csv')
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        combined_csv.to_csv(final_path, index=False)
        logger.success(f"✅ Final Data Saved: {final_path} ({len(combined_csv)} rows)")

if __name__ == "__main__":
    # Test Only
    INPUT_FILE = os.path.join(RAW_DIR, 'user_crawled_products.csv')
    processor = BatchProcessor(
        input_file=INPUT_FILE, 
        description_col='Description',
        batch_size=5,
        max_workers=2
    )
    processor.run_pipeline()