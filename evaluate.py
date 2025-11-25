# -*- coding: utf-8 -*-
import os
import json
import pandas as pd
import time
from google import genai
from google.generativeai import types as genai_types
from flavorgraph_gemini_improved import FlavorGraphRAG, Config

class RAGJudge:
    def __init__(self, api_key: str, model_name: str = "models/gemini-2.5-flash"):
        if api_key == "YOUR_GEMINI_API_KEY":
            raise ValueError("Please provide a valid Gemini API key.")
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.judge_prompt_template = """
        You are an impartial and meticulous AI judge. Your task is to evaluate a generated answer based on a provided context.
        You must determine if the answer is factually consistent with the information given in the context.
        Do not use any external knowledge. Your judgment must be based solely on the provided context.

        Here is the data for your evaluation:
        
        [BEGIN DATA]
        
        *** Question ***
        {question}
        
        *** Ground Truth Context ***
        {context}
        
        *** Generated Answer ***
        {answer}
        
        [END DATA]
        
        **Your Task:**
        1.  Carefully read the Question, the Ground Truth Context, and the Generated Answer.
        2.  Compare the information in the Generated Answer against the Ground Truth Context.
        3.  Determine if the answer contains any information that is NOT supported by the context.
        
        **Output Format:**
        You must respond in a valid JSON format. Your JSON object should have two keys:
        - "score": An integer. 1 if the answer is fully consistent with the context, 0 otherwise.
        - "reasoning": A brief, clear explanation for your score. If the score is 0, specify exactly which part of the answer is inconsistent with the context.

        Example of a correct response:
        {{
          "score": 1,
          "reasoning": "The generated answer accurately lists the nutritional information provided in the context."
        }}
        
        Example of an incorrect response:
        {{
          "score": 0,
          "reasoning": "The generated answer mentions that the recipe is 'low-fat', but this information is not present in the provided context."
        }}

        Now, please provide your evaluation for the data provided above.
        """

    def evaluate(self, question: str, context: str, answer: str) -> dict:
        print("Waiting 5 seconds to respect API rate limit for the judge...")
        time.sleep(5)

        prompt = self.judge_prompt_template.format(
            question=question,
            context=context,
            answer=answer
        )
        try:
            print("Making API call to the judge...")
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt
            )
            json_response_str = response.text.strip().lstrip("```json").rstrip("```")
            return json.loads(json_response_str)
        except Exception as e:
            print(f"An error occurred during judging: {e}")
            return {
                "score": 0,
                "reasoning": f"Failed to get a valid JSON response from the judge model. Error: {e}"
            }

def run_evaluation():
    config = Config()
    try:
        rag_system = FlavorGraphRAG(config)
        rag_system.load_artifacts()
        judge = RAGJudge(api_key=config.GEN_API_KEY)
    except FileNotFoundError:
        print("Artifacts not found. Please run the main RAG script with the --build flag first.")
        return
    except ValueError as e:
        print(f"Configuration Error: {e}")
        return

    try:
        with open("evaluation_set.json", "r") as f:
            evaluation_data = json.load(f)
    except FileNotFoundError:
        print("evaluation_set.json not found. Please create it.")
        return

    results = []
    total_score = 0
    for i, item in enumerate(evaluation_data):
        print(f"\n--- Running Evaluation Case {i+1}/{len(evaluation_data)} ---")
        question = item["question"]
        
        rag_output = rag_system.query_for_evaluation(question)
        
        judgment = judge.evaluate(
            question=rag_output["question"],
            context=rag_output["context"],
            answer=rag_output["generated_answer"]
        )
        
        print(f"  - Question: {question}")
        print(f"  - Judge Score: {judgment.get('score')}")
        print(f"  - Judge Reasoning: {judgment.get('reasoning')}")
        
        result_item = {
            **item,
            "retrieved_context": rag_output["context"],
            "generated_answer": rag_output["generated_answer"],
            "judge_score": judgment.get("score"),
            "judge_reasoning": judgment.get("reasoning")
        }
        results.append(result_item)
        total_score += judgment.get("score", 0)

    output_file = "evaluation_results.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
        
    average_score = (total_score / len(evaluation_data)) * 100 if evaluation_data else 0
    
    print("\n\n===== Evaluation Complete =====")
    print(f"Results saved to {output_file}")
    print(f"Overall Factual Consistency Score: {average_score:.2f}%")
    print("=============================\n")

if __name__ == "__main__":
    run_evaluation()
