from config import *
import gradio as gr


def get_embedding(text):
    response = client.embeddings.create(
        model=MODEL,
        input=text
    )
    return response.data[0].embedding

def ask(question, top_k=5):
    # 1. Retrieve relevant chunks
    query_embedding = get_embedding(redact_text(question))
    response = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=top_k
    )
    results = response.points

    context = "\n\n".join([hit.payload["text"] for hit in results])
    print("Conted Retrived !!!")
    # 2. Ask LLM with context
    prompt = f"""
    You are a helpful assistant. Use the context below to answer the question.

    Context:
    {context}

    Question: {question}

    Answer:
    """
    print("prompt genrated Successfully and asking question to GPT")
    completion = client.chat.completions.create(
        model="gpt-5",  # or gpt-4.1 if you have access
        messages=[{"role": "user", "content": prompt}]
    )
    print("Found result!!!")
    return completion.choices[0].message.content
# if __name__ == "__main__":
#     answer = ask("give me a tps test cases")
#     print("Answer:", answer)

demo = gr.Interface(
    fn=ask,
    inputs=["text"],
    outputs=["text"]
)
demo.launch()