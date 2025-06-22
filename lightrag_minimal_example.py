from lightrag import LightRAG

rag = LightRAG(working_dir="./lightrag_cache")  # Use a simple, valid folder name

rag.insert([
    "Diabetes is a chronic disease that affects millions of people worldwide.",
    "Insulin therapy is a common treatment for type 1 diabetes.",
    "Diabetic foot ulcers are a serious complication of diabetes.",
    "Obesity is a major risk factor for developing type 2 diabetes."
])
print(rag.query("What are the main complications of diabetes?"))