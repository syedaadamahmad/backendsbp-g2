from utils import mongoDB
client = mongoDB.get_mongo_client()
coll = mongoDB.get_collection(client, "general_offers")

doc = coll.find_one()
print(doc)

# If this prints None, your collection is empty.
# If you see a document but no embedding key, your embeddings weren’t created.
# You can rebuild them like this:

# from utils.mongoDB import insert_vector_data
# insert_vector_data("general_offers", "offers.csv")


# (where offers.csv is your source file).