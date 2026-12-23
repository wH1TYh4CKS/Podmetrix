import os

# The server only answers to known Host headers; the test client's is "testserver".
os.environ.setdefault("PODMETRIX_ALLOWED_HOSTS", "testserver")
