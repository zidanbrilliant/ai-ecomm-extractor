import pandas as pd
import os
import sys

# Menambahkan root directory ke sys.path agar bisa import config jika perlu
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Definisikan Path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, 'data', 'raw')
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')

def clean_reference_brands():
    """
    Membersihkan 'Referance Data Brand.csv'
    """
    input_path = os.path.join(RAW_DIR, 'Referance Data Brand.csv')
    output_path = os.path.join(PROCESSED_DIR, 'clean_brands_lookup.csv')
    
    print(f"🔄 Processing Brand Data: {input_path}...")
    
    try:
        if not os.path.exists(input_path):
            print(f"⚠️ Warning: File {input_path} tidak ditemukan.")
            return

        df = pd.read_csv(input_path, sep=';', on_bad_lines='skip', dtype=str)
        df.columns = df.columns.str.strip().str.upper()
        
        required_cols = ['BRAND', 'CATEGORY', 'MANUFACTURER']
        for col in required_cols:
            if col not in df.columns:
                df[col] = ''
        
        for col in required_cols:
            df[col] = df[col].astype(str).str.upper().str.strip()
            df.loc[df[col] == 'NAN', col] = ''

        df = df.drop_duplicates()
        df = df[df['BRAND'] != '']
        
        df.to_csv(output_path, index=False)
        print(f"✅ Brand Data Saved: {output_path} ({len(df)} rows)")
        
    except Exception as e:
        print(f"❌ Error processing brands: {e}")

def clean_category_context():
    """
    Membersihkan Category Description (Support .csv dan .xlsx)
    """
    # Cek file mana yang ada (Prioritas .xlsx karena error kamu tadi xlsx)
    possible_files = [
        'Category Description.xlsx',
        'Category Description.xls',
        'Category Description.csv',
        'Category Description.xlsx - Sheet1.csv'
    ]
    
    input_path = None
    for fname in possible_files:
        full_path = os.path.join(RAW_DIR, fname)
        if os.path.exists(full_path):
            input_path = full_path
            break
            
    if not input_path:
        print(f"❌ Error: Tidak menemukan file Category Description di {RAW_DIR}")
        return

    output_path = os.path.join(PROCESSED_DIR, 'clean_categories_context.csv')
    print(f"🔄 Processing Category Context: {input_path}...")
    
    try:
        # LOGIC DETEKSI FORMAT FILE
        if input_path.endswith('.xlsx') or input_path.endswith('.xls'):
            # Baca sebagai Excel
            df = pd.read_excel(input_path, dtype=str)
        else:
            # Baca sebagai CSV
            df = pd.read_csv(input_path, dtype=str)
        
        # Standardisasi Header
        df.columns = df.columns.str.strip().str.title() 
        
        if 'Category' not in df.columns:
            # Coba cari kolom yang mirip jika typo
            for col in df.columns:
                if 'cat' in col.lower():
                    df.rename(columns={col: 'Category'}, inplace=True)
                    break
            
            if 'Category' not in df.columns:
                raise ValueError(f"Kolom 'Category' tidak ditemukan. Kolom ada: {list(df.columns)}")

        # Forward Fill untuk merged cells
        df['Category'] = df['Category'].ffill()
        df['Category'] = df['Category'].str.strip().str.upper()
        
        # Aggregation Logic
        def aggregate_text(group):
            definitions = group['Definition'].dropna().unique().tolist() if 'Definition' in group else []
            inclusions = group['Inclusion'].dropna().unique().tolist() if 'Inclusion' in group else []
            exclusions = group['Exclusion'].dropna().unique().tolist() if 'Exclusion' in group else []
            
            def_text = f"DEFINITION: {'; '.join(definitions)}." if definitions else ""
            inc_text = f"INCLUDES: {'; '.join(inclusions)}." if inclusions else ""
            exc_text = f"EXCLUDES: {'; '.join(exclusions)}." if exclusions else ""
            
            return f"{def_text} {inc_text} {exc_text}".strip()

        # Pastikan kolom ada
        for col in ['Definition', 'Inclusion', 'Exclusion']:
            if col not in df.columns:
                df[col] = None

        processed_df = df.groupby('Category').apply(aggregate_text).reset_index(name='Context_String')
        
        # Filter kategori kosong
        processed_df = processed_df[processed_df['Context_String'].str.len() > 5]
        
        processed_df.to_csv(output_path, index=False)
        print(f"✅ Category Context Saved: {output_path} ({len(processed_df)} categories)")
        
    except Exception as e:
        print(f"❌ Error processing categories: {e}")

if __name__ == "__main__":
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    print("🚀 Starting Preprocessing Pipeline...")
    clean_reference_brands()
    clean_category_context()
    print("🏁 Preprocessing Complete.")