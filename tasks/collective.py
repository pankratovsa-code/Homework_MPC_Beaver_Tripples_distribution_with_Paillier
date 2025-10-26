import os
import torch
import torch.distributed as dist
import phe
import time
import random
from .config import PAILLIER_KEY_SIZE, MPC_MODULO
import pandas as pd
from . import task

#SEND ENCRYPTED NUMBER TO OTHER WORKER
def send_encrypted(encrypted_num, dst_rank, public_key):
    ciphertext = encrypted_num.ciphertext()
    ciphertext_str = str(ciphertext)
    data_tensor = torch.tensor([ord(c) for c in ciphertext_str], dtype=torch.int16)
    
    # SEND SIZE
    size_tensor = torch.tensor([len(data_tensor)])
    dist.send(size_tensor, dst=dst_rank)
    
    # SEND DATA
    dist.send(data_tensor, dst=dst_rank)


#RECIVE ENCRYPTED NUMBER FROM OTHER WORKER
def recv_encrypted(src_rank, public_key):
    # RECIVE SIZE
    size_tensor = torch.tensor([0])
    dist.recv(size_tensor, src=src_rank)
    
    # RECIVE DATA
    data_tensor = torch.zeros(size_tensor.item(), dtype=torch.int16)
    dist.recv(data_tensor, src=src_rank)
    
    # RECOVER
    ciphertext_str = ''.join(chr(x) for x in data_tensor.tolist())
    ciphertext = int(ciphertext_str)
    
    return phe.EncryptedNumber(public_key, ciphertext)

@task("PaillierBeaverTripplesDistribute")
def PaillierBeaverTripplesDistribute(rank, world_size):
     dist.init_process_group("gloo", rank=rank, world_size=world_size)
     group = dist.new_group(list(range(world_size)))

     columns = ['a', 'b', 'c']
     df = pd.DataFrame(columns=columns)

     key_len = PAILLIER_KEY_SIZE
     number_of_beaver_triplets = 3
     for i in range(number_of_beaver_triplets):
          #CREATE A AND B NUMBERS RANDOMLY
          my_a = random.randint(0, MPC_MODULO)
          my_b = random.randint(0, MPC_MODULO)

          #WORKER 0 GENERATES SK AND PK, SENDS PK
          public_key = None
          private_key = None
          if rank == 0:
               public_key, private_key = phe.paillier.generate_paillier_keypair(n_length=key_len)
               n_str = str(public_key.n)

               n_len = torch.tensor([len(n_str)], dtype=torch.int32)
               dist.send(n_len, dst=1)

               n_tensor = torch.tensor([ord(c) for c in n_str], dtype=torch.int16)
               dist.send(n_tensor, dst=1)
          if rank ==1:
               n_len_recv = torch.tensor([0], dtype=torch.int32)
               dist.recv(n_len_recv, src=0)
               
               n_recv_tensor = torch.zeros(n_len_recv.item(), dtype=torch.int16)
               dist.recv(n_recv_tensor, src=0)
               
               n_recv = int(''.join(chr(x) for x in n_recv_tensor.tolist()))
               public_key = phe.PaillierPublicKey(n=n_recv)

          #WORKER 0 SENDS ENCRYPTED A AND B
          my_enc_a, my_enc_b, other_enc_a, other_enc_b = None, None, None, None
          if rank == 0:
               my_enc_a = public_key.encrypt(my_a)
               my_enc_b = public_key.encrypt(my_b)
               send_encrypted(my_enc_a, 1, public_key)
               send_encrypted(my_enc_b, 1, public_key)
          if rank ==1:
               other_enc_a = recv_encrypted(0, public_key)
               other_enc_b = recv_encrypted(0, public_key)
          
          #WORKERS GENERATE C NUMBERS
          my_t = None
          my_c = None
          if rank == 1:
               my_c = random.randint(0, MPC_MODULO)
               term1 = (my_b * other_enc_a) 
               term2 = (my_a * other_enc_b) 
               term3 =  public_key.encrypt((my_a * my_b - my_c ) % MPC_MODULO)
               my_t =  (term1 + term2 + term3)
               send_encrypted(my_t, 0, public_key)
          if rank == 0:
               my_t =  private_key.decrypt(recv_encrypted(1, public_key))
               my_c = (my_t + my_a * my_b) % MPC_MODULO
          
          data = [
               {'a': my_a, 'b': my_b, 'c': my_c}
          ]


          #WORKER SAVE DATA
          df = pd.concat([df, pd.DataFrame(data)], ignore_index=True)
          
     if rank == 0:
          df.to_csv('/data/p1.csv', index=False)
     if rank == 1:
          df.to_csv('/data/p2.csv', index=False)

     
     dist.destroy_process_group()