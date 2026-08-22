## Design and Implementation of LangChain Expression Language (LCEL) Expressions
### AIM:
To design and implement a LangChain Expression Language (LCEL) expression that utilizes at least two prompt parameters and three key components (prompt, model, and output parser), and to evaluate its functionality by analyzing relevant examples of its application in real-world scenarios.

### PROBLEM STATEMENT:
Design an LCEL pipeline using LangChain with at least two dynamic prompt parameters. Integrate prompt, model, and output parser components to form a complete expression. Evaluate its functionality through real-world query-response scenarios.


### DESIGN STEPS:


#### STEP 1:
Setup API and Environment: Load environment variables using dotenv and set openai.api_key from the local environment.

#### STEP 2:
 Create Prompt and Model: Use LangChain to define a ChatPromptTemplate and initialize ChatOpenAI for text generation.

#### STEP 3:
Build a Retrieval System: Store predefined texts in DocArrayInMemorySearch with OpenAIEmbeddings and create a retriever.

#### STEP 4:
 Define Question-Answering Chain: Use RunnableMap to fetch relevant documents and pass them to a chat model for responses.

#### STEP 5:
Invoke the Chain: Run chain.invoke() with a question to retrieve context-based answers using the LangChain pipeline.

### PROGRAM:
Developed By : Gayathri K

Reg no : 212223230061

SIMPLE CHAIN
```
import os
import openai

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
openai.api_key = os.environ['OPENAI_API_KEY']

from langchain.prompts import ChatPromptTemplate
from langchain.chat_models import ChatOpenAI
from langchain.schema.output_parser import StrOutputParser

model = ChatOpenAI()
output_parser = StrOutputParser()

simple_prompt = ChatPromptTemplate.from_template(
    "Tell me a short joke about {topic}"
)

simple_chain = simple_prompt | model | output_parser

print("------ Simple Chain ------")
response = simple_chain.invoke({"topic": "Chennai"})
print(response)
```

COMPLEX CHAIN
```
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import DocArrayInMemorySearch
from langchain.schema.runnable import RunnableMap

vectorstore = DocArrayInMemorySearch.from_texts(
    [
        "Chennai is the capital city of Tamil Nadu.",
        "Marina Beach is one of the longest urban beaches in the world.",
        "Chennai is famous for South Indian food, Carnatic music, temples, and IT companies."
    ],
    embedding=OpenAIEmbeddings()
)

retriever = vectorstore.as_retriever()

print("\n------ Retrieved Documents ------")
print(retriever.get_relevant_documents("What is Chennai famous for?"))

template = """
Answer the question based only on the following context:

{context}

Question: {question}
"""

rag_prompt = ChatPromptTemplate.from_template(template)

rag_chain = RunnableMap(
    {
        "context": lambda x: retriever.get_relevant_documents(x["question"]),
        "question": lambda x: x["question"],
    }
) | rag_prompt | model | output_parser

print("\n------ More Complex Chain ------")
answer = rag_chain.invoke(
    {
        "question": "What is Chennai famous for?"
    }
)
print(answer)

inputs = RunnableMap({
    "context": lambda x: retriever.get_relevant_documents(x["question"]),
    "question": lambda x: x["question"]
})

inputs = RunnableMap(
    {
        "context": lambda x: retriever.get_relevant_documents(x["question"]),
        "question": lambda x: x["question"],
    }
)


print("\n------ RunnableMap Output ------")
print(inputs.invoke({"question": "What is Chennai famous for?"}))
```

### OUTPUT:
<img width="715" height="60" alt="image" src="https://github.com/user-attachments/assets/0d573919-07bf-4ea7-a698-01751d72f8f4" />

<img width="1336" height="120" alt="image" src="https://github.com/user-attachments/assets/a6c7c47b-d558-4d09-99d0-096243a5cbaf" />

<img width="1055" height="80" alt="image" src="https://github.com/user-attachments/assets/291bdcfa-1138-418e-b58f-2f24648606fe" />

<img width="1347" height="107" alt="image" src="https://github.com/user-attachments/assets/70a6acd2-a375-480d-82f5-2ea43b2d0b9b" />

### RESULT:
The implemented LCEL expression takes at least two prompt parameters, processes them using a model, and formats the output with a parser, demonstrating its effectiveness through real-world examples.
