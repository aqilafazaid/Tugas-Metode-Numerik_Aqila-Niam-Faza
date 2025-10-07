import numpy as np

def g1_B(x, y):
    """Fungsi iterasi untuk x berdasarkan f2."""
    return (57 - y) / (3 * y**2)

def g2_A(x, y):
    """Fungsi iterasi untuk y berdasarkan f1."""
    return (10 - x**2) / x

def fixed_point_seidel(x0, y0, tol=1e-6, max_iter=100):
    """
    Menyelesaikan sistem persamaan non-linear menggunakan metode Gauss-Seidel.
    """
    print("### 2. Metode Iterasi Titik Tetap (Seidel) ###")
    x_k, y_k = x0, y0
    print("----------------------------------------------------------------------")
    print(" Iterasi |    x_k    |    y_k    | Galat Relatif x | Galat Relatif y ")
    print("----------------------------------------------------------------------")
    for k in range(1, max_iter + 1):
        x_old, y_old = x_k, y_k
        try:
            x_k = g1_B(x_old, y_old)
            y_k = g2_A(x_k, y_old) # Menggunakan x_k yang baru
        except ZeroDivisionError:
            print(f"   {k:^5} | Terjadi pembagian dengan nol. Iterasi dihentikan.")
            break
        
        err_x = abs((x_k - x_old) / x_k) if x_k != 0 else float('inf')
        err_y = abs((y_k - y_old) / y_k) if y_k != 0 else float('inf')

        print(f"   {k:^5} | {x_k:^9.7f} | {y_k:^9.7f} |    {err_x:^10.7f}   |    {err_y:^10.7f}   ")

        if err_x < tol and err_y < tol:
            print("----------------------------------------------------------------------")
            print(f"Solusi ditemukan setelah {k} iterasi: x = {x_k}, y = {y_k}")
            return
    print("----------------------------------------------------------------------")
    print(f"Metode tidak konvergen setelah {max_iter} iterasi.")

# --- Eksekusi Kode ---
if __name__ == "__main__":
    fixed_point_seidel(x0=1.5, y0=3.5)