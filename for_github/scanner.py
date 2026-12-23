import socket

target = "192.168.0.38"

with open("../resources/ports.txt") as f:
    ports = [int(line.strip()) for line in f if line.strip()]

for port in ports:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.5)
    if sock.connect_ex((target,port)) == 0:
        try:
            banner = sock.recv(1024)  # read up to 1024 bytes
            print(f"Port {port} open — {banner.decode(errors='ignore').strip()}")
        except socket.timeout:
            print(f"Port {port} open — (no banner)")
    sock.close()