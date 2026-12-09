from app.services.rag import rag_pipeline


from app.services.rag import rag_pipeline

if __name__ == "__main__":
    answer = rag_pipeline("ما هي عاصمة الأردن؟")
    print(answer)