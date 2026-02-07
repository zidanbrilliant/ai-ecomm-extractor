import argparse
from src.batch_processor import BatchProcessor
from src.preprocessing import clean_reference_brands, clean_category_context

def main():
    parser = argparse.ArgumentParser(description="Ecommerce Entity Extractor AI Pipeline")
    parser.add_argument('--step', choices=['preprocess', 'run', 'all'], default='all', help='Step to run')
    parser.add_argument('--input', default='data/raw/testing.csv', help='Input CSV path')
    parser.add_argument('--col', default='product_name', help='Column name for product description')
    parser.add_argument('--workers', type=int, default=2, help='Number of parallel threads')
    
    args = parser.parse_args()

    if args.step in ['preprocess', 'all']:
        print("--- Step 1: Preprocessing ---")
        clean_reference_brands()
        clean_category_context()
    
    if args.step in ['run', 'all']:
        print(f"--- Step 2: Processing Data (Workers: {args.workers}) ---")
        processor = BatchProcessor(
            input_file=args.input,
            description_col=args.col,
            batch_size=100, # Set default production batch
            max_workers=args.workers
        )
        processor.run_pipeline()

if __name__ == "__main__":
    main()