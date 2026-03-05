import redis
import json

# connect redis
r = redis.Redis(host="localhost", port=6379, db=0)


def store_features(user_id, features):

    r.set(user_id, json.dumps(features))


def get_features(user_id):

    data = r.get(user_id)

    if data:

        return json.loads(data)

    return None