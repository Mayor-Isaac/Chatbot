import dotenv
dotenv.load_dotenv()
 
from sentence_transformers import SentenceTransformer, util
 
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def find_closest(query, sentences):
   embeddings = model.encode(sentences) 
   query_embeddings = model.encode(query)
   
   closest_index = 0
   closest_score = -1
   
   for index, vector in enumerate(embeddings):
       similarity = util.cos_sim(vector, query_embeddings).item()
       
       if similarity > closest_score:
           closest_index = index
           closest_score = similarity
           
   return sentences[closest_index]
           
       
 
 
def main():
    sentences = [
    "That is a happy person",
    "That is a happy dog",
    "That is a very happy person",
    "Today is a sunny day"
    ]
    
    query = "I am feeling great today"
    query_embeddings = model.encode(query)
    embeddings = model.encode(sentences)
    
    result = util.semantic_search(query_embeddings, embeddings, top_k=2)
    
    print(result)
    
    # print(f'Embeddings shape: {embeddings.shape}') #Embeddings shape: (4 sentences, 384 dimensional space each)
    
 
if __name__ == "__main__":
     main()