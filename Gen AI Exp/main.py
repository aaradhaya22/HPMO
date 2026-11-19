from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI

model = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash"
)

message = "What is the definition of artificial intelligence? in one paragraph"

response = model.invoke(message)

print(response.text)