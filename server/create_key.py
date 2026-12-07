import secrets
import sys

from sqlalchemy.orm import Session

from db import User, engine, hash_api_key

email = sys.argv[1] if len(sys.argv) > 1 else None
api_key = f"sk-{secrets.token_hex(16)}"

with Session(engine) as session:
    user = User(api_key_hash=hash_api_key(api_key), email=email)
    session.add(user)
    session.commit()
    print(f"User {user.id}: {api_key}")
