import os
import json
import pickle
import pandas as pd
import networkx as nx
from typing import Dict, List, Tuple, Any
import re
import itertools
from sentence_transformers import SentenceTransformer
import faiss
from google import genai
from google.generativeai import types as genai_types

class Config:
    ARTIFACT_DIR = "artifacts_expanded"
    GEN_API_KEY = "YOUR_GEMINI_API_KEY"
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    LLM_MODEL = "models/gemini-2.5-flash"
    TOP_K_RETRIEVAL = 50
    TOP_K_SUBSTITUTION_SEARCH = 200
    MAX_CANDIDATES_FOR_LLM = 10
    HIGH_PROTEIN_THRESHOLD_G = 25
    LOW_PROTEIN_THRESHOLD_G = 10
    HIGH_CARB_THRESHOLD_G = 50
    LOW_CARB_THRESHOLD_G = 20
    HIGH_FAT_THRESHOLD_G = 30
    LOW_FAT_THRESHOLD_G = 10
    HIGH_CALORIE_THRESHOLD = 700
    LOW_CALORIE_THRESHOLD = 400

class FlavorGraphRAG:
    def __init__(self, config: Config):
        self.config = config
        os.makedirs(self.config.ARTIFACT_DIR, exist_ok=True)
        if self.config.GEN_API_KEY == "YOUR_GEMINI_API_KEY":
            raise ValueError("Please replace 'YOUR_GEMINI_API_KEY' with your actual Gemini API key.")
        
        self.llm_client = genai.Client(api_key=self.config.GEN_API_KEY)
        self._load_auxiliary_data()
        self.G = None
        self.index = None
        self.id_map = None
        self.embedding_model = None

    def _hf_chat(self, system_prompt: str, user_prompt: str) -> str:
        full_prompt = f"SYSTEM: {system_prompt}\n\nUSER: {user_prompt}"
        try:
            response = self.llm_client.models.generate_content(model=self.config.LLM_MODEL, contents=full_prompt)
            return response.text or ""
        except Exception as e:
            raise RuntimeError(f"Gemini API error: {e}")

    def _load_auxiliary_data(self):
        print("Loading auxiliary recipe data (ingredients and instructions)...")
        try:
            self.ingredients_df = pd.read_csv("RecipeDB_ingredient_phrase.csv", dtype={'recipe_no': str})
            self.ingredients_df.columns = [c.lower() for c in self.ingredients_df.columns]
            
            with open("RecipeDB_instructions.json", "r", encoding="utf-8") as f:
                instructions_list = json.load(f)
            self.instructions_data = {}
            for item in instructions_list:
                if 'recipe_id' in item and 'steps' in item:
                    recipe_no_str = str(item['recipe_id'])
                    raw_steps = item['steps']
                    processed_steps = []
                    if isinstance(raw_steps, list):
                        processed_steps = raw_steps
                    elif isinstance(raw_steps, str):
                        processed_steps = [s.strip() for s in raw_steps.split('.') if s.strip()]
                    self.instructions_data[recipe_no_str] = processed_steps
            print(f"Auxiliary data loaded. Found {len(self.instructions_data)} recipes with instructions.")
        except FileNotFoundError as e:
            print(f"Warning: Auxiliary data file not found: {e}. Detail lookup will be disabled.")

    def load_data(self):
        print("Loading and cleaning source data...")
        try:
            gen_raw = pd.read_csv("RecipeDB_general.csv")
            gen_raw.columns = [c.lower() for c in gen_raw.columns]
            rename_map = {
                'carbohydrate, by difference (g)': 'carbohydrates',
                'energy (kcal)': 'calories',
                'protein (g)': 'protein',
                'total lipid (fat) (g)': 'fat'
            }
            gen_raw.rename(columns=rename_map, inplace=True)
            gen_raw = gen_raw.loc[:, ~gen_raw.columns.duplicated(keep='first')]
            required_cols = ['recipe_id', 'recipe_title', 'region', 'calories', 'protein', 'fat', 'carbohydrates']
            gen = gen_raw[[col for col in required_cols if col in gen_raw.columns]].copy()

            ingp = pd.read_csv("RecipeDB_ingredient_phrase.csv", dtype={'recipe_no': str})
            ingp.columns = [c.lower() for c in ingp.columns]
            
            ingf = pd.read_csv("RecipeDB_flavor.csv")
            ingf.columns = [c.lower() for c in ingf.columns]
            
            gen = gen.head(100000)
            gen['recipe_id'] = gen['recipe_id'].astype(str)
            ingp = ingp[ingp["recipe_no"].isin(gen["recipe_id"])]

            print(f"Sample sizes → recipes:{len(gen)} | ingredient-rows:{len(ingp)}")
            return gen, ingp, ingf
        except Exception as e:
            print(f"FATAL ERROR during data loading: {e}")
            raise

    def query_for_evaluation(self, user_q: str) -> Dict[str, Any]:
        print("\n" + "="*50 + f"\nEvaluating Query: {user_q}")
        parsed = self.parse_query_with_llm(user_q)

        query_type = parsed.get("query_type")
        if query_type == 'kg_retrieval':
            final_candidates = self.handle_kg_retrieval(parsed)
        elif query_type == 'ingredient_substitution':
            final_candidates = self.handle_ingredient_substitution(parsed)
        else:
            final_candidates = self.handle_semantic_search(parsed)

        if not final_candidates:
            return {
                "question": user_q,
                "context": "No candidates found.",
                "generated_answer": "I couldn't find any suitable candidates matching your request in my knowledge base.",
                "parsed_query": parsed,
                "candidates_found": 0
            }

        context = "No context generated."
        system_prompt = ""
        user_prompt = ""
        
        query_type = parsed.get('query_type')
        target_attributes = parsed.get('target_attribute', [])

        if query_type == 'kg_retrieval':
            system_prompt = "You are a helpful cooking assistant. Present a list of recipes provided to you, including their titles and key nutritional facts in a clear, easy-to-read list format."
            candidate_info = [f"Title: {d.get('title', 'N/A')}, Calories: {d.get('calories', 0):.0f}, Protein: {d.get('protein', 0):.1f}g, Fat: {d.get('fat', 0):.1f}g, Carbs: {d.get('carbohydrates', 0):.1f}g" for _, d in final_candidates]
            context = f"The user asked for a ranked list. The following recipes are the best matches:\n- " + "\n- ".join(candidate_info)
            user_prompt = "Please present this list of recipes to the user."

        elif query_type == 'ingredient_substitution':
            system_prompt = "You are a helpful cooking assistant. Present a list of ingredient substitutes provided to you, with a brief, grounded reason for each based ONLY on its provided attributes."
            candidate_info = [f"Substitute: {d.get('name', 'N/A')}, Category: {d.get('dietcat', 'N/A')}" for _, d in final_candidates]
            context = f"The user wants substitutes for '{parsed.get('entity')}' with constraints: {parsed.get('dietary_constraints')}.\nHere are the matches:\n- " + "\n- ".join(candidate_info)
            user_prompt = "Please present these substitutes to the user."

        else:
            top_recipe = next(((nid, data) for nid, data in final_candidates if data.get('type') == 'recipe'), None)
            if not top_recipe:
                 return {
                    "question": user_q,
                    "context": "Found related items, but no specific recipe.",
                    "generated_answer": "I found some related items, but couldn't find a specific recipe that matched your request.",
                    "parsed_query": parsed,
                    "candidates_found": len(final_candidates)
                }
            
            nid, data = top_recipe
            recipe_title = data.get('title', 'this recipe')
            recipe_no_str = nid.split('::')[1]
            context_parts = []
            
            if 'nutritional_info' in target_attributes or not target_attributes:
                attributes = f"Diet Category: {data.get('recipe_diet_category', 'N/A')}\n" \
                             f"Calories: {data.get('calories', 0):.2f}\n" \
                             f"Protein: {data.get('protein', 0):.2f}g\n" \
                             f"Fat: {data.get('fat', 0):.2f}g\n" \
                             f"Carbohydrates: {data.get('carbohydrates', 0):.2f}g"
                context_parts.append(f"Nutritional Information:\n{attributes}")
            
            ingredient_phrases = self.ingredients_df[self.ingredients_df['recipe_no'] == recipe_no_str]['ingredient_phrase'].tolist()
            if ingredient_phrases:
                context_parts.append("Ingredients:\n- " + "\n- ".join(ingredient_phrases))

            steps = self.instructions_data.get(recipe_no_str, [])
            if steps:
                formatted_steps = "\n".join(f"{i+1}. {step}" for i, step in enumerate(steps))
                context_parts.append(f"Instructions:\n{formatted_steps}")
            
            context = f"Here is the requested information for the recipe '{recipe_title}':\n\n" + "\n\n".join(context_parts)
            system_prompt = "You are a helpful recipe assistant. Present the provided information for the requested recipe in a clear, well-organized format using markdown headers."
            user_prompt = "Please present the requested information for the user."

        final_prompt = f"SYSTEM: {system_prompt}\n\nUSER: Here is the information to use:\n{context}\n\nBased on this, answer the following request: '{user_prompt}'"
        
        try:
            generated_answer = self._hf_chat(system_prompt, final_prompt)
        except Exception as e:
            generated_answer = f"Final answer generation failed: {e}"

        return {
            "question": user_q,
            "context": context,
            "generated_answer": generated_answer,
            "parsed_query": parsed,
            "candidates_found": len(final_candidates)
        }
    
    def build_graph(self, gen: pd.DataFrame, ingp: pd.DataFrame, ingf: pd.DataFrame) -> nx.Graph:
        print("Building knowledge graph from clean data...")
        G = nx.Graph()
        NON_VEGAN_CATS = {"Dairy", "Meat", "Egg", "Poultry", "Seafood"}
        NON_VEG_CATS = {"Meat", "Poultry", "Seafood"}

        unique_ingredients = ingp["ingredient"].dropna().unique()
        for ing in unique_ingredients:
            sub = ingf[ingf["ingredient"].str.lower() == str(ing).lower()]
            G.add_node(f"ing::{ing}", type="ingredient", name=str(ing),
                       flavcat=sub["flavordb_category"].dropna().astype(str).head(1).tolist()[0] if not sub.empty and "flavordb_category" in sub and not sub["flavordb_category"].dropna().empty else "",
                       dietcat=sub["dietrx_category"].dropna().astype(str).head(1).tolist()[0] if not sub.empty and "dietrx_category" in sub and not sub["dietrx_category"].dropna().empty else "")

        for _, row in gen.iterrows():
            recipe_id_str = row['recipe_id']
            recipe_id_node = f"rec::{recipe_id_str}"
            G.add_node(recipe_id_node, type="recipe", title=row.get("recipe_title", ""),
                       region=row.get("region", ""), calories=float(row.get("calories", 0)),
                       protein=float(row.get("protein", 0)), fat=float(row.get("fat", 0)),
                       carbohydrates=float(row.get("carbohydrates", 0)))
            
            recipe_ingredient_cats = set()
            rec_ings = ingp[ingp["recipe_no"] == recipe_id_str]
            for _, ingrow in rec_ings.iterrows():
                ing_name = ingrow["ingredient"]
                ing_node_id = f"ing::{ing_name}"
                if pd.notna(ing_name) and ing_node_id in G:
                    G.add_edge(recipe_id_node, ing_node_id, type="uses")
                    if G.nodes[ing_node_id].get('dietcat'):
                        recipe_ingredient_cats.add(G.nodes[ing_node_id]['dietcat'])

            recipe_category = "Vegan"
            if any(cat in NON_VEG_CATS for cat in recipe_ingredient_cats):
                recipe_category = "Non-Vegetarian"
            elif any(cat in NON_VEGAN_CATS for cat in recipe_ingredient_cats):
                recipe_category = "Vegetarian"
            G.nodes[recipe_id_node]['recipe_diet_category'] = recipe_category
        
        print(f"Graph built with {len(G.nodes)} nodes and {len(G.edges)} edges.")
        return G

    def build_and_save_artifacts(self):
        gen, ingp, ingf = self.load_data()
        self.G = self.build_graph(gen, ingp, ingf)
        
        print("Building embeddings...")
        self.embedding_model = SentenceTransformer(self.config.EMBEDDING_MODEL)
        node_texts, self.id_map = [], {}
        for i, (node, data) in enumerate(self.G.nodes(data=True)):
            text = f"Recipe: {data.get('title', '')} Region: {data.get('region', '')}" if data.get('type') == 'recipe' else f"Ingredient: {data.get('name', '')} Category: {data.get('dietcat', '')}"
            node_texts.append(text)
            self.id_map[i] = node

        embeddings = self.embedding_model.encode(node_texts, show_progress_bar=True, convert_to_numpy=True)
        self.index = faiss.IndexFlatL2(embeddings.shape[1])
        self.index.add(embeddings)
        print("Saving artifacts...")
        with open(os.path.join(self.config.ARTIFACT_DIR, "graph.pkl"), "wb") as f: pickle.dump(self.G, f)
        faiss.write_index(self.index, os.path.join(self.config.ARTIFACT_DIR, "faiss.index"))
        with open(os.path.join(self.config.ARTIFACT_DIR, "id_map.pkl"), "wb") as f: pickle.dump(self.id_map, f)
        print(f"Artifacts saved to {self.config.ARTIFACT_DIR}")

    def load_artifacts(self):
        print("Loading artifacts...")
        with open(os.path.join(self.config.ARTIFACT_DIR, "graph.pkl"), "rb") as f: self.G = pickle.load(f)
        self.index = faiss.read_index(os.path.join(self.config.ARTIFACT_DIR, "faiss.index"))
        with open(os.path.join(self.config.ARTIFACT_DIR, "id_map.pkl"), "rb") as f: self.id_map = pickle.load(f)
        self.embedding_model = SentenceTransformer(self.config.EMBEDDING_MODEL)
        print("Artifacts loaded.")

    def parse_query_with_llm(self, user_q: str) -> dict:
        system_prompt = (
            "You are a JSON-only API. Classify the user's cooking query into a structured format. "
            "The output must have keys: 'query_type', 'entity', 'dietary_constraints', 'numerical_constraints', 'sort_by', 'top_k', and 'target_attribute'.\n"
            "- 'query_type': CRITICAL. 'kg_retrieval' for ranked lists ('top 5', 'highest protein'). 'ingredient_substitution' for replacements. 'semantic_search' for all other queries.\n"
            "- 'entity': The main food item.\n"
            "- 'dietary_constraints': Array of tags like 'vegan', 'high protein'.\n"
            "- 'numerical_constraints': Array of objects like {\"attribute\": \"calories\", \"operator\": \"<\", \"value\": 500}.\n"
            "- 'sort_by': Object like {\"attribute\": \"protein\", \"order\": \"desc\"}. Only for 'kg_retrieval'.\n"
            "- 'top_k': Integer for the number of items (e.g., 3 for 'top 3'). Only for 'kg_retrieval'.\n"
            "- 'target_attribute': Array of strings. Include 'ingredients' or 'instructions' or 'nutritional_info' if asked.\n\n"
            "Example: 'top 3 vegan recipes over 30g protein'\n"
            "{\n"
            "  \"query_type\": \"kg_retrieval\",\n"
            "  \"entity\": \"vegan recipes\",\n"
            "  \"dietary_constraints\": [\"vegan\"],\n"
            "  \"numerical_constraints\": [{\"attribute\": \"protein\", \"operator\": \">\", \"value\": 30}],\n"
            "  \"sort_by\": { \"attribute\": \"protein\", \"order\": \"desc\" },\n"
            "  \"top_k\": 3,\n"
            "  \"target_attribute\": []\n"
            "}\n"
            "Only output the JSON object."
        )
        try:
            response = self._hf_chat(system_prompt, f'Query: "{user_q}"\nReturn JSON only.')
            match = re.search(r"\{[\s\S]*\}", response)
            obj = json.loads(match.group(0))
            for key, default in [("query_type", "semantic_search"), ("entity", ""), ("dietary_constraints", []), ("numerical_constraints", []), ("sort_by", None), ("top_k", None), ("target_attribute", [])]:
                obj.setdefault(key, default)
            return obj
        except Exception as e:
            print(f"LLM parsing failed, using heuristic fallback. Reason: {e}")
            return {"query_type": "semantic_search", "entity": user_q, "dietary_constraints": [], "numerical_constraints": [], "sort_by": None, "top_k": None, "target_attribute": []}

    def _passes_constraints(self, node_data: Dict[str, Any], parsed_query: Dict) -> bool:
        for rule in parsed_query.get('numerical_constraints', []):
            if isinstance(rule, dict) and all(k in rule for k in ['attribute', 'operator', 'value']):
                attr, op, val = rule['attribute'], rule['operator'], rule['value']
                node_val = node_data.get(attr)
                if node_val is None: return False
                if (op == '<' and node_val >= val) or (op == '>' and node_val <= val): return False
        
        for constraint in parsed_query.get('dietary_constraints', []):
            constraint = constraint.lower().strip()
            if node_data.get("type") == "recipe":
                if constraint in ["high protein", "high-protein"] and node_data.get("protein", 0) < self.config.HIGH_PROTEIN_THRESHOLD_G: return False
                if constraint in ["low protein", "low-protein"] and node_data.get("protein", float('inf')) > self.config.LOW_PROTEIN_THRESHOLD_G: return False
                if constraint in ["high carb", "high-carb"] and node_data.get("carbohydrates", 0) < self.config.HIGH_CARB_THRESHOLD_G: return False
                if constraint in ["low carb", "low-carb"] and node_data.get("carbohydrates", float('inf')) > self.config.LOW_CARB_THRESHOLD_G: return False
                if constraint in ["high fat", "high-fat"] and node_data.get("fat", 0) < self.config.HIGH_FAT_THRESHOLD_G: return False
                if constraint in ["low fat", "low-fat"] and node_data.get("fat", float('inf')) > self.config.LOW_FAT_THRESHOLD_G: return False
                if constraint in ["high calorie", "high-calorie"] and node_data.get("calories", 0) < self.config.HIGH_CALORIE_THRESHOLD: return False
                if constraint in ["low calorie", "low-calorie"] and node_data.get("calories", float('inf')) > self.config.LOW_CALORIE_THRESHOLD: return False
                if constraint == 'vegan' and node_data.get('recipe_diet_category') != "Vegan": return False
                if constraint == 'vegetarian' and node_data.get('recipe_diet_category') == "Non-Vegetarian": return False
                if constraint == 'non-vegan' and node_data.get('recipe_diet_category') == "Vegan": return False
        return True

    def handle_kg_retrieval(self, parsed_query: Dict):
        print("Executing direct KG retrieval...")
        all_recipes = [(nid, data) for nid, data in self.G.nodes(data=True) if data.get('type') == 'recipe']
        filtered_recipes = [(nid, data) for nid, data in all_recipes if self._passes_constraints(data, parsed_query)]
        
        sort_by = parsed_query.get('sort_by')
        if sort_by and 'attribute' in sort_by and 'order' in sort_by:
            filtered_recipes.sort(key=lambda item: item[1].get(sort_by['attribute'], 0), reverse=(sort_by['order'] == 'desc'))
        
        top_k = parsed_query.get('top_k') or self.config.MAX_CANDIDATES_FOR_LLM
        return filtered_recipes[:top_k]

    def handle_semantic_search(self, parsed_query: Dict):
        print("Executing semantic search...")
        entity = parsed_query.get("entity", "")
        all_constraints = parsed_query.get('dietary_constraints', [])
        rich_query = " ".join(all_constraints) + " " + entity
        
        q_emb = self.embedding_model.encode([rich_query.strip()], convert_to_numpy=True)
        _, I = self.index.search(q_emb, self.config.TOP_K_RETRIEVAL)
        initial_candidates = [(self.id_map[idx], self.G.nodes[self.id_map[idx]]) for idx in I[0]]
        
        return [(nid, data) for nid, data in initial_candidates if self._passes_constraints(data, parsed_query)][:self.config.MAX_CANDIDATES_FOR_LLM]
        
    def handle_ingredient_substitution(self, parsed_query: Dict):
        print("Executing ingredient substitution...")
        entity = parsed_query.get("entity", "")
        q_emb = self.embedding_model.encode([entity], convert_to_numpy=True)
        _, I = self.index.search(q_emb, self.config.TOP_K_SUBSTITUTION_SEARCH)
        initial_candidates = [(self.id_map[idx], self.G.nodes[self.id_map[idx]]) for idx in I[0]]
        
        substitutes = []
        for nid, data in initial_candidates:
            if data.get('type') == 'ingredient' and entity not in data.get('name', '').lower():
                if self._passes_constraints(data, parsed_query):
                    substitutes.append((nid, data))
        return substitutes[:self.config.MAX_CANDIDATES_FOR_LLM]

    def query(self, user_q: str):
        print("\n" + "="*50 + f"\nUser Query: {user_q}")
        parsed = self.parse_query_with_llm(user_q)
        print(f"\n--- Parsed Query ---\n{json.dumps(parsed, indent=2)}")

        query_type = parsed.get("query_type")
        if query_type == 'kg_retrieval':
            final_candidates = self.handle_kg_retrieval(parsed)
        elif query_type == 'ingredient_substitution':
            final_candidates = self.handle_ingredient_substitution(parsed)
        else:
            final_candidates = self.handle_semantic_search(parsed)

        print(f"\n--- Found {len(final_candidates)} final candidates ---")
        for nid, data in final_candidates:
            details = f"(P: {data.get('protein', 0):.1f}g, C: {data.get('carbohydrates', 0):.1f}g, F: {data.get('fat', 0):.1f}g)" if data.get('type') == 'recipe' else ""
            print(f"  - {nid}: {data.get('title') or data.get('name')} {details}")
            
        answer = self.generate_final_answer(user_q, parsed, final_candidates)
        print("\n--- Final Answer ---")
        print(answer)
        print("="*50 + "\n")
        return answer

    def generate_final_answer(self, user_q: str, parsed_query: Dict, final_candidates: List[Tuple[str, Dict[str, Any]]]) -> str:
        if not final_candidates:
            return "I couldn't find any suitable candidates matching your request in my knowledge base."

        query_type = parsed_query.get('query_type')
        target_attributes = parsed_query.get('target_attribute', [])

        is_detailed_recipe_view = (
            query_type == 'semantic_search' and
            final_candidates and # Ensures the list is not empty
            final_candidates[0][1].get('type') == 'recipe'
        )

        if is_detailed_recipe_view:
            nid, data = final_candidates[0]
            recipe_title = data.get('title', 'this recipe')
            recipe_no_str = nid.split('::')[1]
            context_parts = []
            
            wants_nutrients = 'nutritional_info' in target_attributes or not target_attributes
            wants_ingredients = 'ingredients' in target_attributes or not target_attributes
            wants_instructions = 'instructions' in target_attributes or not target_attributes

            if wants_nutrients:
                attributes = (f"Diet Category: {data.get('recipe_diet_category', 'N/A')}\n"
                              f"Calories: {data.get('calories', 0):.2f}\n"
                              f"Protein: {data.get('protein', 0):.2f}g\n"
                              f"Fat: {data.get('fat', 0):.2f}g\n"
                              f"Carbohydrates: {data.get('carbohydrates', 0):.2f}g")
                context_parts.append(f"**Nutritional Information**\n{attributes}")
            
            if wants_ingredients:
                ingredient_phrases = self.ingredients_df[self.ingredients_df['recipe_no'] == recipe_no_str]['ingredient_phrase'].tolist()
                if ingredient_phrases:
                    context_parts.append("**Ingredients**\n- " + "\n- ".join(ingredient_phrases))

            if wants_instructions:
                steps = self.instructions_data.get(recipe_no_str, [])
                if steps:
                    formatted_steps = "\n".join(f"{i+1}. {step}" for i, step in enumerate(steps))
                    context_parts.append(f"**Instructions**\n{formatted_steps}")
            
            if not context_parts:
                return f"I found the recipe '{recipe_title}', but I was unable to retrieve the specific details you asked for."
                
            context = f"Here is the requested information for the recipe '{recipe_title}':\n\n" + "\n\n".join(context_parts)
            system_prompt = "You are a helpful recipe assistant. Present the provided information for the requested recipe in a clear, well-organized format using markdown headers."
            user_prompt = "Please present the requested information for the user."

        elif query_type == 'kg_retrieval':
            system_prompt = "You are a helpful cooking assistant. Present a list of recipes provided to you, including their titles and key nutritional facts in a clear, easy-to-read list format."
            candidate_info = [f"Title: {d.get('title', 'N/A')}, Calories: {d.get('calories', 0):.0f}, Protein: {d.get('protein', 0):.1f}g, Fat: {d.get('fat', 0):.1f}g, Carbs: {d.get('carbohydrates', 0):.1f}g" for _, d in final_candidates]
            context = f"The user asked for a ranked list. The following recipes are the best matches:\n- " + "\n- ".join(candidate_info)
            user_prompt = "Please present this list of recipes to the user."

        elif query_type == 'ingredient_substitution':
            system_prompt = "You are a helpful cooking assistant. Present a list of ingredient substitutes provided to you, with a brief, grounded reason for each based ONLY on its provided attributes."
            candidate_info = [f"Substitute: {d.get('name', 'N/A')}, Category: {d.get('dietcat', 'N/A')}" for _, d in final_candidates]
            context = f"The user wants substitutes for '{parsed_query.get('entity')}' with constraints: {parsed_query.get('dietary_constraints')}.\nHere are the matches:\n- " + "\n- ".join(candidate_info)
            user_prompt = "Please present these substitutes to the user."

        else:
            return f"I found some information, but I'm not sure how to format it for your request. Here is the raw data: {final_candidates}"

        final_prompt = f"SYSTEM: {system_prompt}\n\nUSER: Here is the information to use:\n{context}\n\nBased on this, answer the following request: '{user_prompt}'"
        try:
            return self._hf_chat(system_prompt, final_prompt)
        except Exception as e:
            print(f"Final answer generation failed: {e}")
            return f"I found the information, but had trouble formatting the response. Here is the raw data:\n{context}"
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Conversational RAG for Recipes")
    parser.add_argument("--build", action="store_true", help="Build and save all artifacts from source data.")
    parser.add_argument("--ask", type=str, help="Ask a question to the RAG system.")
    args = parser.parse_args()

    config = Config()
    rag_system = FlavorGraphRAG(config)

    if args.build:
        rag_system.build_and_save_artifacts()
    elif args.ask:
        try:
            rag_system.load_artifacts()
            rag_system.query(args.ask)
        except FileNotFoundError:
            print("Artifacts not found. Please run with --build first.")
        except ValueError as e:
            print(f"Configuration Error: {e}")
    else:
        try:
            rag_system.load_artifacts()
            print("\nRAG System loaded. Enter your queries or type 'exit' to quit.")
            while True:
                query = input(">> ")
                if query.lower() == 'exit':
                    break
                rag_system.query(query)
        except FileNotFoundError:
            print("Artifacts not found. Please run with --build first to create them.")
        except Exception as e:
            print(f"An unexpected error occurred: {e}")