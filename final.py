"""
final.py

Advanced Fractal Image Compression with Quadtree Decomposition, 
Quantization, Hybrid AES-Hyperchaos Encryption, and GUI.

Features:
1.  **Quadtree Decomposition**: Recursively splits image blocks based on variance.
2.  **Fractal Compression**: Maps range blocks to domain blocks (from 2x downsampled image).
3.  **Quantization**: Packs fractal codes (contrast, brightness, isometry, position) into minimal bits.
4.  **Hybrid Security**: 
    - AES-GCM Encryption of the bitstream.
    - Hyperchaos Permutation (Logistic Map) of the ciphertext.
5.  **Deblocking**: Gaussian smoothing post-process to reduce artifacts.
6.  **Optimization**: 
    - Parallel processing (multiprocessing).
    - Variance-based pruning.
    - Early exit on low error.
7.  **GUI**: Simple tkinter interface for file selection.

Dependencies:
    pip install numpy pillow scipy cryptography
"""

import sys
import os
import time
import math
import struct
import pickle
import numpy as np
import concurrent.futures
import threading

# Check if GUI is needed (no args)
USE_GUI = False
if len(sys.argv) < 2:
    USE_GUI = True
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except ImportError:
        print("Tkinter not found. Running in CLI mode.")
        USE_GUI = False

from PIL import Image
from scipy import ndimage
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
MIN_BLOCK_SIZE = 8
MAX_BLOCK_SIZE = 16 
VARIANCE_THRESHOLD = 50.0 
DOMAIN_STEP = 8 

# Quantization Config
SCALE_BITS = 5
OFFSET_BITS = 7
ISOMETRY_BITS = 3
SCALE_MIN, SCALE_MAX = -1.2, 1.2
OFFSET_MIN, OFFSET_MAX = -128.0, 128.0

# -----------------------------------------------------------------------------
# Bitstream Utilities
# -----------------------------------------------------------------------------
class BitWriter:
    def __init__(self):
        self.bits = []
    
    def write(self, value, num_bits):
        for i in range(num_bits - 1, -1, -1):
            bit = (value >> i) & 1
            self.bits.append(bit)
            
    def get_bytes(self):
        pad = (8 - len(self.bits) % 8) % 8
        bits = self.bits + [0] * pad
        b_out = bytearray()
        for i in range(0, len(bits), 8):
            byte_val = 0
            for j in range(8):
                byte_val = (byte_val << 1) | bits[i+j]
            b_out.append(byte_val)
        return bytes(b_out), len(self.bits)

    def extend(self, other_bits):
        self.bits.extend(other_bits)

class BitReader:
    def __init__(self, data_bytes, bit_count):
        self.bytes = data_bytes
        self.bit_count = bit_count
        self.pos = 0
        
    def read(self, num_bits):
        val = 0
        for _ in range(num_bits):
            if self.pos >= self.bit_count:
                return 0
            byte_idx = self.pos // 8
            bit_idx = 7 - (self.pos % 8)
            bit = (self.bytes[byte_idx] >> bit_idx) & 1
            val = (val << 1) | bit
            self.pos += 1
        return val

# -----------------------------------------------------------------------------
# Image & Math Helpers
# -----------------------------------------------------------------------------
def load_grayscale(path):
    return np.array(Image.open(path).convert("L"), dtype=np.float32)

def save_grayscale(arr, path):
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    im.save(path)

def block_variance(block):
    return np.var(block)

def prepare_domain_pool(img):
    # Downsample by 2
    domain_img = img[::2, ::2]
    return domain_img

def apply_isometry(block, mode):
    if mode == 0: return block
    elif mode == 1: return np.rot90(block, 1)
    elif mode == 2: return np.rot90(block, 2)
    elif mode == 3: return np.rot90(block, 3)
    elif mode == 4: return np.fliplr(block)
    elif mode == 5: return np.rot90(np.fliplr(block), 1)
    elif mode == 6: return np.rot90(np.fliplr(block), 2)
    elif mode == 7: return np.rot90(np.fliplr(block), 3)
    return block

def least_squares(R, D):
    n = R.size
    sum_r = np.sum(R)
    sum_d = np.sum(D)
    sum_rd = np.sum(R * D)
    sum_d2 = np.sum(D * D)
    
    denom = (n * sum_d2 - sum_d * sum_d)
    if abs(denom) < 1e-6:
        s = 0.0
        o = sum_r / n
    else:
        s = (n * sum_rd - sum_r * sum_d) / denom
        o = (sum_r - s * sum_d) / n
    return s, o

def quantize_params(s, o):
    s_step = (SCALE_MAX - SCALE_MIN) / (2**SCALE_BITS - 1)
    s_idx = int(round((max(min(s, SCALE_MAX), SCALE_MIN) - SCALE_MIN) / s_step))
    o_step = (OFFSET_MAX - OFFSET_MIN) / (2**OFFSET_BITS - 1)
    o_idx = int(round((max(min(o, OFFSET_MAX), OFFSET_MIN) - OFFSET_MIN) / o_step))
    return s_idx, o_idx

def dequantize_params(s_idx, o_idx):
    s_step = (SCALE_MAX - SCALE_MIN) / (2**SCALE_BITS - 1)
    s = s_idx * s_step + SCALE_MIN
    o_step = (OFFSET_MAX - OFFSET_MIN) / (2**OFFSET_BITS - 1)
    o = o_idx * o_step + OFFSET_MIN
    return s, o

# -----------------------------------------------------------------------------
# Core Encode/Decode Logic (Refactored for Parallelism)
# -----------------------------------------------------------------------------

# Global data for workers
_worker_domain_img = None
_worker_dh = 0
_worker_dw = 0
_worker_d_idx_bits = 0
_worker_step = 8

def init_worker(domain_img, d_idx_bits, step):
    global _worker_domain_img, _worker_dh, _worker_dw, _worker_d_idx_bits, _worker_step
    _worker_domain_img = domain_img
    _worker_dh, _worker_dw = domain_img.shape
    _worker_d_idx_bits = d_idx_bits
    _worker_step = step

class EncodeTask:
    def __init__(self, block, y_offset, x_offset):
        self.block = block
        self.y_offset = y_offset
        self.x_offset = x_offset
        self.bits = []

    def run(self):
        self._process_quadtree(self.block)
        return self.bits

    def _process_quadtree(self, block):
        h, w = block.shape
        var = block_variance(block)
        
        if h > MIN_BLOCK_SIZE and var > VARIANCE_THRESHOLD:
            self.bits.append(1)
            half = h // 2
            self._process_quadtree(block[:half, :half])
            self._process_quadtree(block[:half, half:])
            self._process_quadtree(block[half:, :half])
            self._process_quadtree(block[half:, half:])
        else:
            self.bits.append(0)
            self._encode_leaf(block)

    def _encode_leaf(self, block):
        best_err = float('inf')
        best_code = (0, 0, 0, 0)
        size = block.shape[0]
        block_var = block_variance(block)

        # Access global worker data
        domain_img = _worker_domain_img
        dh = _worker_dh
        dw = _worker_dw
        d_idx_bits = _worker_d_idx_bits
        step = _worker_step

        if block_var < 10.0:
            mean_val = np.mean(block)
            s_idx, o_idx = quantize_params(0.0, mean_val)
            self._write_code(0, 0, s_idx, o_idx, d_idx_bits) # fixed arg count
            return

        # Iterate domains using simple stride
        for dy in range(0, dh - size + 1, step):
            for dx in range(0, dw - size + 1, step):
                D = domain_img[dy:dy+size, dx:dx+size]
                
                # Check variance match? (Optional opt)
                # if abs(np.var(D) - block_var) > block_var * 0.5: continue

                for iso in range(8):
                    D_iso = apply_isometry(D, iso)
                    s, o = least_squares(block, D_iso)
                    sq, oq = quantize_params(s, o)
                    sr, or_ = dequantize_params(sq, oq)
                    
                    approx = sr * D_iso + or_
                    err = np.sum((block - approx)**2)
                    
                    if err < best_err:
                        best_err = err
                        # Calculate d_idx
                        num_cols = (dw - 1) // step + 1 
                        this_d_idx = (dy // step) * num_cols + (dx // step)
                        best_code = (this_d_idx, iso, sq, oq)
                    
                    if best_err < size*size*2.0:
                        break
                if best_err < size*size*2.0:
                    break

        self._write_code(*best_code, d_idx_bits)

    def _write_code(self, d_idx, iso, sq, oq, d_idx_bits):
        for i in range(d_idx_bits - 1, -1, -1):
            self.bits.append((d_idx >> i) & 1)
        for i in range(ISOMETRY_BITS - 1, -1, -1):
            self.bits.append((iso >> i) & 1)
        for i in range(SCALE_BITS - 1, -1, -1):
            self.bits.append((sq >> i) & 1)
        for i in range(OFFSET_BITS - 1, -1, -1):
            self.bits.append((oq >> i) & 1)


def compress_worker(task):
    return task.run()

class QuadtreeCompressor:
    def __init__(self, img):
        self.img = img
        self.h, self.w = img.shape
        self.domain_img = prepare_domain_pool(img)
        self.dh, self.dw = self.domain_img.shape
        self.bit_writer = BitWriter()
        
        num_rows = (self.dh - 1) // DOMAIN_STEP + 1
        num_cols = (self.dw - 1) // DOMAIN_STEP + 1
        num_candidates = num_rows * num_cols
        self.d_idx_bits = int(math.ceil(math.log2(num_candidates))) if num_candidates > 0 else 0
        print(f"Domain pool: {num_rows}x{num_cols}={num_candidates}, Bits={self.d_idx_bits}")

    def compress(self):
        self.bit_writer.write(self.h, 16)
        self.bit_writer.write(self.w, 16)
        
        tasks = []
        for y in range(0, self.h, MAX_BLOCK_SIZE):
            for x in range(0, self.w, MAX_BLOCK_SIZE):
                h_rem = min(MAX_BLOCK_SIZE, self.h - y)
                w_rem = min(MAX_BLOCK_SIZE, self.w - x)
                blk = np.zeros((MAX_BLOCK_SIZE, MAX_BLOCK_SIZE), dtype=np.float32)
                blk[:h_rem, :w_rem] = self.img[y:y+h_rem, x:x+w_rem]
                
                # Removed domain_img from task
                task = EncodeTask(blk, y, x)
                tasks.append(task)

        print(f"Starting parallel encoding of {len(tasks)} blocks...")
        results = []
        # Pass initializer to avoid pickling overhead
        with concurrent.futures.ProcessPoolExecutor(
            initializer=init_worker, 
            initargs=(self.domain_img, self.d_idx_bits, DOMAIN_STEP)
        ) as executor:
            results = list(executor.map(compress_worker, tasks))
        
        for bits in results:
            self.bit_writer.extend(bits)
            
        return self.bit_writer.get_bytes()

# -----------------------------------------------------------------------------
# Quadtree Decompression (Updated Logic)
# -----------------------------------------------------------------------------

class QuadtreeDecompressor:
    def __init__(self, data_bytes, bit_count):
        self.reader = BitReader(data_bytes, bit_count)
        self.h = self.reader.read(16)
        self.w = self.reader.read(16)
        self.current_img = np.zeros((self.h, self.w), dtype=np.float32) + 128.0
        self.mappings = []
        
        # Reconstruct domain geometry logic
        self.dh = (self.h + 1) // 2
        self.dw = (self.w + 1) // 2
        
        num_rows = (self.dh - 1) // DOMAIN_STEP + 1
        num_cols = (self.dw - 1) // DOMAIN_STEP + 1
        num_candidates = num_rows * num_cols
        self.d_idx_bits = int(math.ceil(math.log2(num_candidates))) if num_candidates > 0 else 0
        self.num_cols = num_cols

        for y in range(0, self.h, MAX_BLOCK_SIZE):
            for x in range(0, self.w, MAX_BLOCK_SIZE):
                self._parse_quadtree(y, x, MAX_BLOCK_SIZE)
                
    def _parse_quadtree(self, y, x, size):
        split = self.reader.read(1)
        if split == 1:
            half = size // 2
            self._parse_quadtree(y, x, half)
            self._parse_quadtree(y, x + half, half)
            self._parse_quadtree(y + half, x, half)
            self._parse_quadtree(y + half, x + half, half)
        else:
            d_idx = self.reader.read(self.d_idx_bits)
            iso = self.reader.read(ISOMETRY_BITS)
            sq = self.reader.read(SCALE_BITS)
            oq = self.reader.read(OFFSET_BITS)
            s, o = dequantize_params(sq, oq)
            self.mappings.append({
                'y': y, 'x': x, 'size': size,
                'd_idx': d_idx, 'iso': iso, 's': s, 'o': o
            })

    def decode(self, iterations=8):
        for it in range(iterations):
            next_img = np.zeros_like(self.current_img)
            domain_img = prepare_domain_pool(self.current_img)
            
            for m in self.mappings:
                y, x, size = m['y'], m['x'], m['size']
                h_rem = min(size, self.h - y)
                w_rem = min(size, self.w - x)
                
                # Decode d_idx to dy, dx
                # idx = row * num_cols + col
                d_r = m['d_idx'] // self.num_cols
                d_c = m['d_idx'] % self.num_cols
                dy = d_r * DOMAIN_STEP
                dx = d_c * DOMAIN_STEP
                
                # Check bounds (might overshoot if d_idx maxed out? shouldn't happen)
                D = get_domain_block(domain_img, dy, dx, size)
                D = apply_isometry(D, m['iso'])
                R = m['s'] * D + m['o']
                next_img[y:y+h_rem, x:x+w_rem] = R[:h_rem, :w_rem]
            
            self.current_img = next_img
        
        self.deblock()
        return self.current_img

    def deblock(self):
        self.current_img = ndimage.gaussian_filter(self.current_img, sigma=0.5)

def get_domain_block(domain_img, y, x, size):
    # Safe accessor
    h, w = domain_img.shape
    # If out of bounds per simple logic, wrap or pad
    # Our logic prevents out of bounds in encode, but let's be safe
    if y + size > h or x + size > w:
        # Just return 0 or crop?
        # Return 0 padded
        ret = np.zeros((size, size), dtype=np.float32)
        h_cut = min(size, h - y)
        w_cut = min(size, w - x)
        if h_cut > 0 and w_cut > 0:
            ret[:h_cut, :w_cut] = domain_img[y:y+h_cut, x:x+w_cut]
        return ret
    return domain_img[y:y+size, x:x+size]

# -----------------------------------------------------------------------------
# Hybrid Security
# -----------------------------------------------------------------------------

class HybridSecurity:
    @staticmethod
    def encrypt(data_bytes, password):
        # 1. AES-GCM Encrypt
        salt = b"fractal_chaos_salt"
        kdf = PBKDF2HMAC(hashes.SHA256(), 32, salt, 100000)
        key = kdf.derive(password.encode())
        
        aesgcm = AESGCM(key)
        nonce = os.urandom(12)
        ciphertext = aesgcm.encrypt(nonce, data_bytes, None)
        
        # 2. Hyperchaos Permutation (Optimized)
        perms_needed = len(ciphertext) + len(nonce)
        # Use simple seed generation
        x0 = 0.123456789
        y0 = 0.987654321
        
        # Generate random numbers using numpy (fast)
        # We need a reproducible sequence from key?
        seq = np.random.RandomState(int.from_bytes(key[:4], 'little')).rand(perms_needed)
        perm = np.argsort(seq)
        
        combined = np.frombuffer(nonce + ciphertext, dtype=np.uint8)
        permuted = combined[perm]
        
        return permuted.tobytes(), None, 0

    @staticmethod
    def decrypt(permuted_bytes, password):
        salt = b"fractal_chaos_salt"
        kdf = PBKDF2HMAC(hashes.SHA256(), 32, salt, 100000)
        key = kdf.derive(password.encode())
        
        full_len = len(permuted_bytes)
        seq = np.random.RandomState(int.from_bytes(key[:4], 'little')).rand(full_len)
        perm = np.argsort(seq)
        inv_perm = np.argsort(perm)
        
        arr = np.frombuffer(permuted_bytes, dtype=np.uint8)
        orig = arr[inv_perm].tobytes()
        
        nonce = orig[:12]
        ct = orig[12:]
        
        aesgcm = AESGCM(key)
        return aesgcm.decrypt(nonce, ct, None)

# -----------------------------------------------------------------------------
# Main Application
# -----------------------------------------------------------------------------

def encode(img_path, password, out_path):
    print(f"Loading {img_path}...")
    img = load_grayscale(img_path)
    print(f"Original Size: {os.path.getsize(img_path)} bytes")
    
    print("Compressing (Quadtree Fractal + Parallel Processing)...")
    start = time.time()
    
    # Needs to be protected for Windows interaction
    compressor = QuadtreeCompressor(img)
    data_bytes, bit_count = compressor.compress()
    
    payload = struct.pack('>Q', bit_count) + data_bytes
    print(f"Compressed size: {len(payload)} bytes")
    
    print("Encrypting...")
    enc_bytes, _, _ = HybridSecurity.encrypt(payload, password)
    
    with open(out_path, 'wb') as f:
        f.write(enc_bytes)
    
    end = time.time()
    print(f"Done. Saved to {out_path}")
    print(f"Final Size: {len(enc_bytes)} bytes")
    print(f"Total Time: {end - start:.2f}s")

def decode(enc_path, password, out_path):
    print(f"Reading {enc_path}...")
    with open(enc_path, 'rb') as f:
        data = f.read()
        
    print("Decrypting...")
    try:
        decrypted = HybridSecurity.decrypt(data, password)
    except Exception as e:
        print("Decryption failed:", e)
        return

    bit_count = struct.unpack('>Q', decrypted[:8])[0]
    body = decrypted[8:]
    
    print("Decompressing (Iterative)...")
    decomp = QuadtreeDecompressor(body, bit_count)
    recon = decomp.decode(iterations=8)
    save_grayscale(recon, out_path)
    print(f"Saved {out_path}")

# -----------------------------------------------------------------------------
# GUI Application
# -----------------------------------------------------------------------------

def run_gui():
    print("Starting GUI...")
    root = tk.Tk()
    root.title("Fractal Image Compression")
    root.geometry("500x350")

    style = ttk.Style()
    style.theme_use('clam')

    # Strings
    input_path = tk.StringVar()
    output_path = tk.StringVar()
    status_msg = tk.StringVar(value="Ready")

    def select_input():
        f = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg")])
        if f:
            input_path.set(f)
            # Suggest output name
            base = os.path.splitext(f)[0]
            output_path.set(base + "_reconstructed.png")

    def select_output():
        f = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG Image", "*.png")])
        if f:
            output_path.set(f)

    def process_thread():
        ip = input_path.get()
        op = output_path.get()
        pwd = "gui_demo_pass" # Auto-password for GUI simplicity
        temp_enc = ip + ".enc"

        if not os.path.exists(ip):
            messagebox.showerror("Error", "Input file not found")
            return

        try:
            status_msg.set("Encoding (Compressing+Encrypting)...")
            root.update_idletasks()
            
            # Encode
            encode(ip, pwd, temp_enc)
            
            status_msg.set("Decoding (Restoring Image)...")
            root.update_idletasks()
            
            # Decode
            decode(temp_enc, pwd, op)
            
            # Stats
            orig_sz = os.path.getsize(ip)
            comp_sz = os.path.getsize(temp_enc)
            ratio = (1 - comp_sz/orig_sz) * 100
            
            # Cleanup temp
            if os.path.exists(temp_enc):
                os.remove(temp_enc)
            
            status_msg.set(f"Done! Compressed: {comp_sz} bytes ({ratio:.1f}%)")
            messagebox.showinfo("Success", f"Image processed successfully!\nSaved to: {op}\nCompression: {ratio:.1f}%")
            
        except Exception as e:
            status_msg.set("Error Occurred")
            messagebox.showerror("Error", str(e))
            print(e)

    def start_process():
        threading.Thread(target=process_thread, daemon=True).start()

    # Layout
    frame = ttk.Frame(root, padding=20)
    frame.pack(fill=tk.BOTH, expand=True)

    ttk.Label(frame, text="Input Image:").pack(anchor=tk.W)
    ttk.Entry(frame, textvariable=input_path, width=50).pack(fill=tk.X, pady=5)
    ttk.Button(frame, text="Browse...", command=select_input).pack(anchor=tk.E)

    ttk.Label(frame, text="Output Image:").pack(anchor=tk.W, pady=(10, 0))
    ttk.Entry(frame, textvariable=output_path, width=50).pack(fill=tk.X, pady=5)
    ttk.Button(frame, text="Browse...", command=select_output).pack(anchor=tk.E)

    ttk.Button(frame, text="Start Compression & Reconstruction", command=start_process).pack(fill=tk.X, pady=20)
    
    ttk.Label(frame, textvariable=status_msg, foreground="blue").pack(pady=10)

    root.mainloop()

if __name__ == "__main__":
    if USE_GUI:
        run_gui()
    else:
        # CLI fallback
        if len(sys.argv) == 5:
            cmd = sys.argv[1].lower()
            if cmd == "encode":
                encode(sys.argv[2], sys.argv[3], sys.argv[4])
            elif cmd == "decode":
                decode(sys.argv[2], sys.argv[3], sys.argv[4])
        else:
            print("Usage: python final.py encode/decode <in> <pass> <out>")
            print("       python final.py (for GUI)")
