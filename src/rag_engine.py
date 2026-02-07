import os
import shutil
import pandas as pd
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from loguru import logger
import sys

# Import config untuk path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
try:
    from src.config import PROCESSED_DIR, VECTOR_DB_DIR
except ImportError:
    # Fallback jika dijalankan manual
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')
    VECTOR_DB_DIR = os.path.join(BASE_DIR, 'vector_store', 'chroma_db')

class RAGProvider:
    def __init__(self, reset_db=False):
        """
        Inisialisasi RAG Engine.
        :param reset_db: Jika True, akan menghapus DB lama dan membuat ulang dari CSV.
        """
        self.embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vector_store = None
        self.retriever = None
        self.brand_lookup = [] # List of brands sorted by length
        
        # 1. Load Brand Lookup (Heuristic / Exact Match)
        self._load_brand_database()
        
        # 2. Setup Vector DB (Semantic Search)
        self._setup_vector_db(reset_db)

    def _load_brand_database(self):
        """
        Memuat data brand ke memory untuk pencarian keyword cepat (Greedy Match).
        """
        brand_path = os.path.join(PROCESSED_DIR, 'clean_brands_lookup.csv')
        if os.path.exists(brand_path):
            df = pd.read_csv(brand_path)
            # Ambil kolom BRAND, drop duplicate, pastikan string
            brands = df['BRAND'].dropna().unique().astype(str).tolist()
            
            # SORTING PENTING: Urutkan dari yang terpanjang ke terpendek
            # Agar 'Coca Cola' terdeteksi sbg 'Coca Cola', bukan cuma 'Coca'.
            self.brand_lookup = sorted(brands, key=len, reverse=True)
            logger.info(f"✅ Brand Database Loaded: {len(self.brand_lookup)} brands in memory.")
        else:
            logger.warning(f"⚠️ Brand file not found at {brand_path}. Brand detection will be skipped.")

    def _setup_vector_db(self, reset_db):
        """
        Inisialisasi ChromaDB. Jika kosong, ingest data dari CSV.
        """
        # Cek apakah DB sudah ada isinya
        db_exists = os.path.exists(VECTOR_DB_DIR) and len(os.listdir(VECTOR_DB_DIR)) > 0

        if reset_db and db_exists:
            logger.warning("🔄 Resetting Vector Database...")
            shutil.rmtree(VECTOR_DB_DIR)
            db_exists = False

        if not db_exists:
            logger.info("🗄️ Vector DB not found. Building from scratch...")
            self._ingest_data()
        else:
            logger.info("resume🗄️ Loading existing Vector DB...")
            self.vector_store = Chroma(
                persist_directory=VECTOR_DB_DIR,
                embedding_function=self.embedding_model
            )
        
        # Set retriever standard (k=3 artinya ambil 3 konteks paling mirip)
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})

    def _ingest_data(self):
        """
        Membaca clean_categories_context.csv dan memasukkannya ke ChromaDB
        """
        cat_path = os.path.join(PROCESSED_DIR, 'clean_categories_context.csv')
        if not os.path.exists(cat_path):
            raise FileNotFoundError(f"File {cat_path} tidak ditemukan. Jalankan preprocessing.py dulu!")

        df = pd.read_csv(cat_path)
        documents = []

        for _, row in df.iterrows():
            # Format Text yang akan di-embed
            # Kita gabungkan Category Name agar semantic search lebih kuat
            content = f"CATEGORY: {row['Category']}\nINFO: {row['Context_String']}"
            
            # Metadata berguna untuk filtering jika diperlukan nanti
            meta = {"category_name": row['Category']}
            
            doc = Document(page_content=content, metadata=meta)
            documents.append(doc)

        # Create Chroma DB
        self.vector_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embedding_model,
            persist_directory=VECTOR_DB_DIR
        )
        logger.success(f"✅ Ingested {len(documents)} category contexts into ChromaDB.")

    def find_potential_brands(self, text):
        """
        Fungsi Cepat (Non-LLM) untuk mendeteksi brand di teks.
        Menggunakan Greedy Matching (mencari brand terpanjang yang cocok).
        """
        text_upper = text.upper()
        found_brands = []
        
        # Simple iteration - untuk jutaan baris, bisa dioptimalkan pakai algo Aho-Corasick
        # Tapi untuk < 10.000 brands, loop ini masih sangat cepat (<10ms)
        for brand in self.brand_lookup:
            # Tambahkan spasi (" BRAND ") agar tidak match "SAMSUNG" di dalam kata "SAMSUNGS"
            # Atau gunakan boundary regex. Disini kita pakai simple 'in' dulu untuk kecepatan.
            if brand in text_upper:
                found_brands.append(brand)
                # Opsional: Jika ingin cuma 1 brand, langsung break
                # break 
        
        return found_brands[:3] # Kembalikan top 3 kandidat brand

    def get_relevant_context(self, product_description):
        """
        Fungsi Utama yang dipanggil oleh Agent.
        Return: String konteks yang relevan untuk dimasukkan ke Prompt.
        """
        # 1. Retrieval Kategori (Semantic)
        docs = self.retriever.invoke(product_description)
        context_text = "\n\n".join([d.page_content for d in docs])
        
        return context_text

# --- Testing Section (Run file ini langsung untuk tes) ---
if __name__ == "__main__":
    # Setup
    rag = RAGProvider(reset_db=False)
    
    # Test Case
    sample_product = "Sabun cair Lifebuoy anti bakteri kemasan refill 450ml"
    
    print(f"\n🧪 Input: {sample_product}")
    
    # 1. Test Brand Search
    brands = rag.find_potential_brands(sample_product)
    print(f"🔍 Detected Brands (Fast Search): {brands}")
    
    # 2. Test Category Context
    context = rag.get_relevant_context(sample_product)
    print(f"📚 Retrieved Context:\n{'-'*20}\n{context}\n{'-'*20}")