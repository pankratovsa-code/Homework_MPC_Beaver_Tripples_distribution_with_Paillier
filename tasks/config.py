import os
PAILLIER_KEY_SIZE = int(os.getenv("KEY_SIZE", 2046))
MPC_MODULO = int(os.getenv("MPC_MODULO", pow(2,64)))
