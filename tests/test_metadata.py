from utils import rag_retriever
from utils.rag_retriever import retriever
from utils import mongoDB
client = mongoDB.connect_db()
db = client.get_database("smartbhaiDB")

doc = db["general_offers"].find_one()
print(type(doc["_id"]), doc["_id"])

print(type(db["payment_offers"].find_one()["_id"]))

docs = retriever.invoke("test")  # any dummy query
for d in docs:
    print("RAW DOC:", d)
    print("TYPE:", type(d))
    print("HAS metadata:", hasattr(d, "metadata"))
    if hasattr(d, "metadata"):
        print("metadata keys:", d.metadata.keys())
        print("_id from metadata:", d.metadata.get("_id"))
        print("type(_id):", type(d.metadata.get("_id")))

print(type(docs[0]))
print(dir(docs[0]))
print(docs[0])