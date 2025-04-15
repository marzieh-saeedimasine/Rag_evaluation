# synthetic_qa_pipeline.py
import pandas as pd
import os
import argparse
import random
import yaml
import openai
from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate


# Load configuration from config.yml
with open("config.yaml", "r") as config_file:
    config = yaml.safe_load(config_file)

import os
os.environ["OPENAI_API_KEY"] = config["openai_api_key"]


# Create LLM with API key
llm = ChatOpenAI(
    model_name="gpt-4o",
    temperature=0.5,
    max_tokens=200,
)


class SyntheticQA:
    def __init__(self, llm, context):
        self.llm = llm
        self.context = context

    def generate_synthetic_query(self):
        prompt = PromptTemplate.from_template(
            """
           "Your task is to formulate a question from given context satisfying the rules given below:
           1. The question should be fully answered from the given context.
           2. The question should be framed from a part that contains non-trivial information.
           3. The answer should not contain any links.
           4. The question should be of moderate difficulty.
           5. The question must be reasonable and must be understood and responded to by humans.
           6. Do not use phrases that ’provided context’, etc in the question."
           Context: {context}

           Answer:
            """
        )
        prompt = prompt.format(context=self.context)
        return self.llm.predict(prompt).strip()

    def generate_synthetic_answer(self, question):
        prompt = PromptTemplate.from_template(
            """
            You are an expert question-answering system. You must create an answer for the provided question.
            The answer must be answerable within the context of the document. 
            Provide the answer alone without any additional text or formatting.\n\n

            Question: {question}
            Context: {context}

            Answer:
            """
        ).format(context=self.context, question=question)
        return self.llm.predict(prompt).strip()

    def generate_contradictory_answer(self, question):
        prompt = PromptTemplate.from_template(
            """
            Create an answer for the given question that contradicts the provided context.
            You should create false information that disagrees with what exists within the content.\n\n

            Question: {question}
            Context: {context}

            Answer:
            """
        ).format(context=self.context, question=question)
        return self.llm.predict(prompt).strip()

    def generate_ungrounded_answer(self, question):
        prompt = PromptTemplate.from_template(
            """
            Given the following question, you answer it with your self-knowledge and not based on the provided context. 
            Note that the answer shouldnt be based on the context.\n\n

            Question: {question}
            Context: {context} 
            """
        ).format(context=self.context, question=question)
        return self.llm.predict(prompt).strip()


class Labeling:
    def __init__(self, llm):
        self.llm = llm

    def Context_Relevance_Scoring(self, document, question):
        prompt = PromptTemplate.from_template(
            """
            Given the following question and document, you must analyze the provided document and determine whether it is sufficient for answering the question. 
            In your evaluation, you should consider the content of the document and how it relates to the provided question. 
            Output your final verdict by strictly following this format: "[[Yes]]" if the document is sufficient and "[[No]]" if the document provided is not sufficient. 
            Do not provide any additional explanation for your decision.

            Question: {question} 
            Document: {document}
            """
        ).format(document=document, question=question)
        return self.llm.predict(prompt).strip()

    def Answer_Faithfulness_Scoring(self, document, question, answer):
        prompt = PromptTemplate.from_template(
            """
            Given the following question, document, and answer, you must analyze the provided answer and determine whether it is faithful to the contents of the document. 
            The answer must not offer new information beyond the context provided in the document. 
            The answer also must not contradict information provided in the document. 
            Output your final verdict by strictly following this format: "[[Yes]]" if the answer is faithful to the document and "[[No]]" if the answer is not faithful to the document. 
            Do not provide any additional explanation for your decision.

            Question: {question} 
            Document: {document} 
            Answer: {answer}
            """
        ).format(document=document, question=question, answer=answer)
        return self.llm.predict(prompt).strip()

    def Answer_Relevance_Scoring(self, document, question, answer):
        prompt = PromptTemplate.from_template(
            """
            Given the following question, document, and answer, you must analyze the provided answer and document before determining whether the answer is relevant for the provided question. 
            In your evaluation, you should consider whether the answer addresses all aspects of the question and provides only correct information from the document for answering the question. 
            Output your final verdict by strictly following this format: "[[Yes]]" if the answer is relevant for the given question and "[[No]]" if the answer is not relevant for the given question. 
            Do not provide any additional explanation for your decision.

            Question: {question}  
            Document: {document} 
            Answer: {answer}
            """
        ).format(document=document, question=question, answer=answer)
        return self.llm.predict(prompt).strip()

    def Factual_Correctness_Scoring(self, document, question, answer, response):
        prompt = PromptTemplate.from_template(
            """
            Given the following question, answer and response and evaluate the factual correctness of the chatbot response in relation to the ground truth answer.
            Carefully analyze the chatbot response and the ground truth answer by considering the following:
            Does the response correctly address the question?
            Does the response align with the ground truth answer?
            Output your final verdict by strictly following this format: "[[Yes]]" if the response is factually correct based on the ground truth answer. "[[No]]" if the response is incorrect or does not align with the ground truth answer.
            Do not provide any additional explanation for your decision.

            Question: {question}  
            Document: {document} 
            Answer: {answer}
            Response: {response}
            """
        ).format(document=document, question=question, answer=answer, response=response)
        return self.llm.predict(prompt).strip()


class DatasetGenerator:
    def __init__(self, llm):
        self.llm = llm

    def generate(self, df, context_col="chunk_text"):
        results = []
        for _, row in df.iterrows():
            qa = SyntheticQA(self.llm, row[context_col])
            question = qa.generate_synthetic_query()
            synthetic = qa.generate_synthetic_answer(question)
            contradiction = qa.generate_contradictory_answer(question)
            ungrounded = qa.generate_ungrounded_answer(question)

            results.append({
                "query": question,
                "context": row[context_col],
                "grounded_answer": synthetic,
                "ungrounded_answer": ungrounded,
                "poor_answer": contradiction
            })
        return pd.DataFrame(results)

    def Dataset_context_relevance(self, qa_df):
        qa_df = qa_df.copy()
        
        # Create shuffled_context column
        contexts = qa_df["context"].tolist()

        def get_random_context(exclude):
            return random.choice([c for c in contexts if c != exclude])

        qa_df["shuffled_context"] = qa_df["context"].apply(get_random_context)

        labeler = Labeling(self.llm)
        positives, negatives = [], []

        # Positive examples
        for _, row in qa_df.iterrows():
            score = labeler.Context_Relevance_Scoring(row["context"], row["query"])
            if score == "[[Yes]]":
                positives.append({
                    "query": row["query"],
                    "context": row["context"],
                #   "answer": row["synthetic_answer"],
                    "context_relevance_Label": score
                })

        # Negative examples using shuffled context
        for _, row in qa_df.iterrows():
            if pd.isna(row["shuffled_context"]):
                continue
            score = labeler.Context_Relevance_Scoring(row["shuffled_context"], row["query"])
            if score == "[[No]]":
                negatives.append({
                    "query": row["query"],
                    "context": row["shuffled_context"],
                #   "answer": row["synthetic_answer"],
                    "context_relevance_Label": score
                })

        return pd.concat([pd.DataFrame(positives), pd.DataFrame(negatives)], ignore_index=True)


    def Dataset_answer_faithfulness(self, qa_df):
        labeler = Labeling(self.llm)
        positives, negatives = [], []

        for _, row in qa_df.iterrows():
            score = labeler.Answer_Faithfulness_Scoring(row["context"], row["query"], row["grounded_answer"])
            if score == "[[Yes]]":
                positives.append({
                    "query": row["query"],
                    "context": row["context"],
                    "answer": row["grounded_answer"],
                    "answer_faithfulness_Label": score
                })

        for _, row in qa_df.iterrows():
            score = labeler.Answer_Faithfulness_Scoring(row["context"], row["query"], row["ungrounded_answer"])
            if score == "[[No]]":
                negatives.append({
                    "query": row["query"],
                    "context": row["context"],
                    "answer": row["ungrounded_answer"],
                    "answer_faithfulness_Label": score
                })

        return pd.concat([pd.DataFrame(positives), pd.DataFrame(negatives)], ignore_index=True)

    def Dataset_answer_relevance(self, qa_df):
        labeler = Labeling(self.llm)
        positives, negatives = [], []

        for _, row in qa_df.iterrows():
            score = labeler.Answer_Relevance_Scoring(row["context"], row["query"], row["grounded_answer"])
            if score == "[[Yes]]":
                positives.append({
                    "query": row["query"],
                    "context": row["context"],
                    "answer": row["grounded_answer"],
                    "answer_relevance_Label": score
                })

        for _, row in qa_df.iterrows():
            score = labeler.Answer_Relevance_Scoring(row["context"], row["query"], row["poor_answer"])
            if score == "[[No]]":
                negatives.append({
                    "query": row["query"],
                    "context": row["context"],
                    "answer": row["poor_answer"],
                    "answer_relevance_Label": score
                })

        return pd.concat([pd.DataFrame(positives), pd.DataFrame(negatives)], ignore_index=True)

    def Dataset_factual_correctness(self, qa_df):
        # Create an instance of SyntheticQA
        for i in range(len(qa_df)):
            context = qa_df.iloc[i]["context"]
            qa_generator = SyntheticQA(self.llm,context)
            qa_df.at[i, "response"] = qa_generator.generate_synthetic_answer(qa_df.iloc[i]["query"])
        
        labeler = Labeling(self.llm)
        positives, negatives = [], []

        # Positive examples
        for _, row in qa_df.iterrows():
            score = labeler.Factual_Correctness_Scoring(row["context"], row["query"], row["grounded_answer"], row["response"])
            if score == "[[Yes]]":
                positives.append({
                    "query": row["query"],
                    "context": row["context"],
                    "answer": row["grounded_answer"],
                    "response": row["response"],
                    "factual_correctness_Label": score
                })

        # Negative examples
        for _, row in qa_df.iterrows():
            score = labeler.Factual_Correctness_Scoring(row["context"], row["query"],row["grounded_answer"], row["poor_answer"])
            if score == "[[No]]":
                negatives.append({
                    "query": row["query"],
                    "context": row["context"],
                    "answer": row["grounded_answer"],
                    "response": row["poor_answer"],
                    "factual_correctness_Label": score
                })

        return pd.concat([pd.DataFrame(positives), pd.DataFrame(negatives)], ignore_index=True)



def main(df, output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)

    llm = ChatOpenAI(temperature=0)  # Or your preferred LLM setup
    generator = DatasetGenerator(llm)

    print("Generating synthetic QA dataset...")
    qa_df = generator.generate(df)
    qa_df.to_csv(f"{output_dir}/synthetic_qa.csv", index=False)

    print("Generating context relevance dataset...")
    context_relevance_df = generator.Dataset_context_relevance(qa_df)
    context_relevance_df.to_csv(f"{output_dir}/dataset_context_relevance.csv", index=False)

    print("Generating answer faithfulness dataset...")
    answer_faithfulness_df = generator.Dataset_answer_faithfulness(qa_df)
    answer_faithfulness_df.to_csv(f"{output_dir}/dataset_answer_faithfulness.csv", index=False)

    print("Generating answer relevance dataset...")
    answer_relevance_df = generator.Dataset_answer_relevance(qa_df)
    answer_relevance_df.to_csv(f"{output_dir}/dataset_answer_relevance.csv", index=False)

    print("Generating factual correctness dataset...")
    factual_correctness_df = generator.Dataset_factual_correctness(qa_df)
    factual_correctness_df.to_csv(f"{output_dir}/dataset_factual_correctness.csv", index=False)

    print("All datasets have been generated and saved to:", output_dir)


if __name__ == "__main__":
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Generate QA datasets.")
    parser.add_argument("input_csv", type=str, help="Path to the input CSV file with context.")
    parser.add_argument("--output_dir", type=str, help="Directory to save output CSV files.", default="outputs")

    args = parser.parse_args()

    # Read input CSV as DataFrame and generate datasets for different evaluation metrics
    df = pd.read_csv(args.input_csv)
    main(df,output_dir=args.output_dir)