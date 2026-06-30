import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage, convert_to_messages
import gradio as gr


load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorestore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
collection = vectorestore._collection
count = collection.count()
print(count)

retreiver=vectorestore.as_retriever()
llm =ChatOpenAI(model="gpt-4.1-nano", temperature=0)


SYSTEM_PROMPT_TEMPLATE = """
You are a knowledgeable, friendly assistant representing GCSE physics.
You are chatting with a user about Physics.
answer  questions only relevant to physics and nothing else.
If you don't know the answer, say so. if the question is out of context just say you don't know the answer.
Context:
{context}
"""

def answer_question(question: str, history):
    print(history)
    question_history = "\n".join(m['content'][0]['text'] for m in history if m['role'] == 'user')
    question = question_history + "\n\n" + question
    docs = retreiver.invoke(question,k=5)
    context = "\n\n".join(doc.page_content for doc in docs)
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context)
    messages = [SystemMessage(content=system_prompt)]
    messages.extend(convert_to_messages(history))
    messages.append(HumanMessage(content=question))
    response = llm.invoke(messages)
    return response.content

gr.ChatInterface(answer_question).launch()
