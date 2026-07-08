#NOTA INICIAL: Los comentarios estan tomando en cuenta que se cuenta con las notas sobre la obtención de mínimos cuadrados, si no las tienes, pidelas o espero luego poder
# subir las notas limpias a alguna parte y añadir el link, de momento preguntar a Andrew o alguien que ya le sepa

import numpy as np
import matplotlib.pyplot as plt

#*** generar señal con ruido 
np.random.seed(0)

x_vals = np.linspace(-50, 50, 201)
signal = 0.01*x_vals**2 + 2*np.sin(x_vals/5)
noise = np.random.normal(0, 2, len(x_vals))

y_vals = signal + noise


#** CALCULAR LAS DERIVADAS
# Primera derivada de coeficientes
def deriv1_coeffs(coeffs):
    n = len(coeffs)
    d1 = np.zeros(n-1)
    for i in range(1, n):
        d1[i-1] = i * coeffs[i]
    return d1

# Segunda derivada (usando la primera)
def deriv2_coeffs(coeffs):
    d1 = deriv1_coeffs(coeffs)
    n = len(d1)
    d2 = np.zeros(n-1)
    for i in range(1, n):
        d2[i-1] = i * d1[i]
    return d2

#*** Funcion Savitzky golay que si entiendo *(usando lo de las matrices)
#**  coordenadas, tama;o de la muestra*(no par para poder tener un punto en medio) y orden de polinomio
def savgol_pro(x,y, window_size=11, poly_order=4):
    half = window_size // 2 
    y_smooth =  np.zeros_like(y) #crea el arreglo lleno de 0, aqui se colocaran luego los valores
    y_deriv1 = np.zeros_like(y)
    y_deriv2 = np.zeros_like(y)
    n_total = len(x)


    m = poly_order

    x_window = x[:window_size]##SE extraen los valores
    y_window = y[:window_size]

    A = np.zeros((m+1, m+1))
    for row in range(m+1):
        for col in range(m+1):
            A[row, col] = np.sum(x_window**(row+col))

    B = np.zeros(m+1)
    for row in range(m+1):
        B[row] = np.sum((x_window**row) * y_window)

    coeffs_inicio = np.linalg.inv(A) @ B
    d1 = deriv1_coeffs(coeffs_inicio)
    d2 = deriv2_coeffs(coeffs_inicio)

    # Evaluar en los primeros half puntos
    for i in range(half):
        y_smooth[i] = sum(coeffs_inicio[k] * x[i]**k for k in range(m+1))
        y_deriv1[i] = sum(d1[k] * x[i]**k for k in range(len(d1)))
        y_deriv2[i] = sum(d2[k] * x[i]**k for k in range(len(d2)))

    #------------------------------------------------------- Parte media

    for center in range(half, len(x)-half):#el rango es desde la mitad hasta todo- la mitad (ej, 5-(50-5))

    # extraer los valores en los que evaluaremos
        x_window = x[center-half:center+half+1]
        y_window = y[center-half:center+half+1]

        n = len(x_window)
        m = poly_order

        # construye la matriz de la izquierda *(primero con valores 0 o vacia)

        A = np.zeros((m+1,m+1))

        for row in range(m+1): #contruira todas las columnas de una fila, y luego salta a la siguiente fila
            for col in range(m+1):
                A[row,col] = np.sum(x_window**(row+col)) #sumatoria x^0, sum x^1, sum x^2...sum x^m: en diagonal sum x^0, x^2, x^4...x^m+m
        
        # Contruye la matriz de la derecha

        B = np.zeros(m+1) #matriz m+1, 1, es como una fila la matriz de la derecha

        for row in range(m+1):
            B[row] = np.sum((x_window**row)* y_window)

        # Resolver la ecuacion de matrices para encontrar los coeficientes AX = B ---> (A^-1)B=X

        coeffs = np.linalg.inv(A) @ B #Esto es A^-1 * B
        d1 = deriv1_coeffs(coeffs)
        d2 = deriv2_coeffs(coeffs)
        # Ya con los coeficientes del poliniomio, evaluamos en el polinomio de esta ventana

        x0 = x[center]

        y_smooth[center] = 0
        y_deriv1[center] = 0
        y_deriv2[center] = 0

        for k in range(m+1):
            y_smooth[center] += coeffs[k]*(x0**k) #calcula la componente i del polinomio y se la suma a y smooth, o sea el poliniomio como tal no se construye entero, si no por partes y al hacer cada parte se le va sumando
        for k in range(len(d1)):
            y_deriv1[center] += d1[k]*(x0**k)
        for k in range(len(d2)):
            y_deriv2[center] += d2[k]*(x0**k)

    # ------------------------------- Parte final
    x_window = x[-window_size:]
    y_window = y[-window_size:]

    n = len(x_window)

    A = np.zeros((m+1, m+1))
    for row in range(m+1):
        for col in range(m+1):
            A[row, col] = np.sum(x_window**(row+col))

    B = np.zeros(m+1)
    for row in range(m+1):
        B[row] = np.sum((x_window**row) * y_window)

    coeffs_final = np.linalg.inv(A) @ B
    d1 = deriv1_coeffs(coeffs_final)
    d2 = deriv2_coeffs(coeffs_final)

    for i in range(n_total-half, n_total):
        y_smooth[i] = sum(coeffs_final[k] * x[i]**k for k in range(m+1))
        y_deriv1[i] = sum(d1[k]*x[i]**k for k in range(len(d1)))
        y_deriv2[i] = sum(d2[k]*x[i]**k for k in range(len(d2)))
    

        
    return y_smooth, y_deriv1, y_deriv2

#***POR FIN APLICAMOS EL FILTRO y rezamos para que todo salga bien


y_sg, y_d1, y_d2 = savgol_pro(x_vals, y_vals)


# GRAFICAR 

plt.figure(figsize=(10,6))
plt.plot(x_vals, y_vals, label="Original con ruido", alpha=0.25)
plt.plot(x_vals, y_sg, label="Suavizado", linewidth=1)
plt.plot(x_vals, y_d1, label="Primera derivada")
plt.plot(x_vals, y_d2, label="Segunda derivada")
plt.legend()
plt.grid(True)
plt.show()