"""
Lector de placas bolivianas con CNN + Tesseract OCR
Formato de placa Bolivia: DDDD-LLL (4 digitos + 3 letras)
Ejemplo: 2345-ABC

USO:
  Entrenar con carpeta pics/:
    python3 lector_placas_bolivia_v2.py entrenar

  Leer una placa:
    python3 lector_placas_bolivia_v2.py leer foto.jpg

  Leer con OCR:
    python3 lector_placas_bolivia_v2.py leer foto.jpg --ocr
"""

import cv2
import numpy as np
import os
import sys
import json
import glob
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import pytesseract
from PIL import Image
import re

# Configurar Tesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'


# ─────────────────────────────────────────────
# 1. MODELO CNN
# ─────────────────────────────────────────────

class CNNPlaca:
    """
    Red Neuronal Convolucional para reconocimiento de caracteres
    Arquitectura:
        Conv2D 32 (3x3) -> ReLU -> MaxPool2D (2x2)
        Conv2D 64 (3x3) -> ReLU -> MaxPool2D (2x2)
        Conv2D 128 (3x3) -> ReLU -> MaxPool2D (2x2)
        Flatten -> Dense 128 -> Dropout 0.5 -> Dense 36 (Softmax)
    """
    CLASES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    
    def __init__(self, input_shape=(28, 28, 1), num_classes=36):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        
    def construir_modelo(self):
        """Arquitectura CNN
        
        NOTA: Con imagenes 28x28 solo se permiten 2 MaxPool(2x2).
        Despues del 1er pool: 13x13, despues del 2do: 5x5.
        Un 3er MaxPool colapsaria el tensor a 1x1 inutilizando Conv3.
        """
        model = models.Sequential([
            # Primera capa convolucional: 28x28 -> 26x26 -> MaxPool -> 13x13
            layers.Conv2D(32, (3, 3), activation='relu', padding='same',
                          input_shape=self.input_shape),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Segunda capa convolucional: 13x13 -> 13x13 -> MaxPool -> 6x6
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Tercera capa convolucional: 6x6 -> 6x6 (SIN MaxPool, mantiene espacio)
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Dropout(0.25),
            
            # Capas Fully Connected
            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def predecir(self, X):
        """Predice la clase para un conjunto de imagenes"""
        if len(X.shape) == 3:
            X = X.reshape(-1, *self.input_shape)
        elif len(X.shape) == 2:
            X = X.reshape(-1, 28, 28, 1)
        
        probs = self.model.predict(X, verbose=0)
        return probs
    
    def predecir_clase(self, X):
        """Predice la clase y retorna los caracteres"""
        probs = self.predecir(X)
        idx = np.argmax(probs, axis=1)
        return [self.CLASES[i] for i in idx]
    
    def entrenar(self, X, Y, epocas=50, batch_size=32, validation_split=0.2):
        """Entrena el modelo CNN"""
        if len(X.shape) == 2:
            X = X.reshape(-1, 28, 28, 1)
        
        Y_oh = tf.keras.utils.to_categorical(Y, num_classes=self.num_classes)
        
        # Early stopping y reduccion de learning rate
        # patience escalado para no cortar antes de las 200 epocas minimas
        patience_stop = max(50, epocas // 4)
        patience_lr   = max(20, epocas // 10)
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=patience_stop,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=patience_lr,
                min_lr=1e-7
            ),
            keras.callbacks.ModelCheckpoint(
                "modelo_placa_cnn_best.keras",
                monitor='val_loss',
                save_best_only=True,
                verbose=0
            )
        ]
        
        historia = self.model.fit(
            X, Y_oh,
            epochs=epocas,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1
        )
        
        return historia
    
    def guardar(self, ruta="modelo_placa_cnn.h5"):
        """Guarda el modelo en disco"""
        if self.model:
            self.model.save(ruta)
            print(f" Modelo CNN guardado en {ruta}")
    
    def cargar(self, ruta="modelo_placa_cnn.h5"):
        """Carga el modelo desde disco"""
        if os.path.exists(ruta):
            self.model = models.load_model(ruta)
            print(f" Modelo CNN cargado desde {ruta}")
            return True
        else:
            print(f" No se encontro el modelo: {ruta}")
            return False

# ─────────────────────────────────────────────
# 2. PREPROCESAMIENTO MEJORADO
# ─────────────────────────────────────────────

class PreprocesadorImagen:
    @staticmethod
    def ecualizar_histograma(gris):
        """Aplica CLAHE (ecualizacion adaptativa)"""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        return clahe.apply(gris)
    
    @staticmethod
    def mejorar_contraste(gris):
        """Mejora el contraste usando ecualizacion adaptativa"""
        # Normalizacion gamma
        gamma = 1.5
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 
                         for i in np.arange(0, 256)]).astype("uint8")
        gamma_corregida = cv2.LUT(gris, table)
        
        # Ecualizacion de histograma adaptativa
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        ecualizada = clahe.apply(gamma_corregida)
        
        return ecualizada
    
    @staticmethod
    def eliminar_ruido(gris):
        """Elimina ruido usando diferentes tecnicas"""
        # Filtro bilateral para preservar bordes
        bilateral = cv2.bilateralFilter(gris, 9, 75, 75)
        
        # Filtro mediano para eliminar sal y pimienta
        mediana = cv2.medianBlur(bilateral, 3)
        
        return mediana
    
    @staticmethod
    def binarizar_imagen(gris, metodo='otsu'):
        """Binariza la imagen con diferentes metodos"""
        if metodo == 'otsu':
            _, binaria = cv2.threshold(gris, 0, 255, 
                                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif metodo == 'adaptive':
            binaria = cv2.adaptiveThreshold(gris, 255, 
                                           cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY, 11, 2)
        else:  # global
            _, binaria = cv2.threshold(gris, 127, 255, cv2.THRESH_BINARY)
        
        return binaria
    
    @staticmethod
    def preprocesar_para_tesseract(gris):
        """Preprocesamiento especifico para Tesseract"""
        # Mejorar contraste
        mejorada = PreprocesadorImagen.mejorar_contraste(gris)
        
        # Eliminar ruido
        limpia = PreprocesadorImagen.eliminar_ruido(mejorada)
        
        # Binarizar
        binaria = PreprocesadorImagen.binarizar_imagen(limpia, 'adaptive')
        
        # Operaciones morfologicas para mejorar caracteres
        kernel = np.ones((2,2), np.uint8)
        binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel)
        binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, kernel)
        
        return binaria
    
    @staticmethod
    def preprocesar_para_cnn(gris):
        """Preprocesamiento especifico para CNN"""
        # Mejorar contraste
        mejorada = PreprocesadorImagen.mejorar_contraste(gris)
        
        # Ecualizar histograma
        ecualizada = PreprocesadorImagen.ecualizar_histograma(mejorada)
        
        # Normalizar a [0, 1]
        normalizada = ecualizada.astype(np.float32) / 255.0
        
        return normalizada

# ─────────────────────────────────────────────
# 3. VISIoN MEJORADA
# ─────────────────────────────────────────────

def cargar_imagen(ruta):
    """Carga la imagen con preprocesamiento mejorado"""
    img = cv2.imread(ruta)
    if img is None:
        raise FileNotFoundError(f"No se pudo abrir: {ruta}")
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Aplicar preprocesamiento mejorado
    gris = PreprocesadorImagen.mejorar_contraste(gris)
    gris = PreprocesadorImagen.eliminar_ruido(gris)
    
    return img, gris

def detectar_region_placa_mejorado(gris, img_original=None, debug=False):
    """Deteccion mejorada de placa usando multiples tecnicas"""
    
    # Multiples metodos de deteccion de bordes
    bordes_metodos = []
    
    # Metodo 1: Canny tradicional
    blur = cv2.GaussianBlur(gris, (5, 5), 0)
    canny = cv2.Canny(blur, 50, 150)
    bordes_metodos.append(canny)
    
    # Metodo 2: Canny con umbrales adaptativos
    canny_adapt = cv2.Canny(blur, 30, 100)
    bordes_metodos.append(canny_adapt)
    
    # Metodo 3: Gradiente de Sobel
    sobelx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
    sobel = np.sqrt(sobelx**2 + sobely**2)
    sobel = np.uint8(np.clip(sobel, 0, 255))
    bordes_metodos.append(sobel)
    
    # Combinar metodos
    bordes_combinados = np.zeros_like(bordes_metodos[0])
    for b in bordes_metodos:
        bordes_combinados = cv2.bitwise_or(bordes_combinados, b)
    
    # Morfologia para conectar componentes
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    bordes_dilatados = cv2.dilate(bordes_combinados, kernel, iterations=2)
    bordes_erosionados = cv2.erode(bordes_dilatados, kernel, iterations=1)
    
    # Encontrar contornos
    contornos, _ = cv2.findContours(bordes_erosionados, 
                                    cv2.RETR_EXTERNAL, 
                                    cv2.CHAIN_APPROX_SIMPLE)
    
    # Filtrar contornos por relacion de aspecto y area
    candidatos = []
    for cnt in contornos:
        area = cv2.contourArea(cnt)
        if area < 1000  or area > 100000:
            continue
        
        rect = cv2.minAreaRect(cnt)
        w, h = rect[1]
        if w == 0 or h == 0:
            continue
        
        # Relacion de aspecto para placa boliviana (~2.5:1 a 5:1)
        ratio = max(w, h) / min(w, h)
        if 1.5 < ratio < 7.0:
            # Calcular orientacion
            angulo = rect[2]
            if angulo > 45:
                angulo = 90 - angulo
            
            # Puntuar candidato
            puntaje = area * (1 + abs(angulo) / 100)
            candidatos.append((puntaje, cnt, rect))
    
    if not candidatos:
        
        return gris
    
    # Ordenar por puntaje y tomar el mejor
    candidatos.sort(key=lambda x: x[0], reverse=True)
    _, _, mejor_rect = candidatos[0]
    
    # Transformacion de perspectiva mejorada
    box = cv2.boxPoints(mejor_rect)
    box = box.astype(np.int32)
    
    if debug and img_original is not None:
        img_debug = img_original.copy()
        cv2.drawContours(img_debug, [box], 0, (0, 255, 0), 3)
        cv2.imshow("Deteccion Placa", img_debug)
        cv2.waitKey(1000)
        cv2.destroyAllWindows()
    
    # Obtener la placa con transformacion de perspectiva
    src = box.astype("float32")
    w = int(max(np.linalg.norm(src[0]-src[1]), np.linalg.norm(src[2]-src[3])))
    h = int(max(np.linalg.norm(src[1]-src[2]), np.linalg.norm(src[3]-src[0])))
    
    if w == 0 or h == 0:
        return gris
    
    dst = np.array([[0,0], [w,0], [w,h], [0,h]], dtype="float32")
    M = cv2.getPerspectiveTransform(src, dst)
    placa = cv2.warpPerspective(gris, M, (w, h))
    
    # Mejorar la region de la placa
    placa = PreprocesadorImagen.mejorar_contraste(placa)
    placa = PreprocesadorImagen.eliminar_ruido(placa)
    
    return placa

def segmentar_caracteres_mejorado(region, debug=False):
    """Segmentacion mejorada de caracteres"""
    alto, ancho = region.shape
    
    # Asegurar orientacion correcta
    if alto > ancho:
        region = cv2.rotate(region, cv2.ROTATE_90_CLOCKWISE)
        alto, ancho = region.shape
    
    # Preprocesar para segmentacion
    region = PreprocesadorImagen.mejorar_contraste(region)
    region = PreprocesadorImagen.eliminar_ruido(region)
    
    # Binarizacion adaptativa
    _, binaria = cv2.threshold(region, 0, 255, 
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Operaciones morfologicas para conectar caracteres rotos
    kernel = np.ones((2,2), np.uint8)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, kernel)
    
    # Analisis de proyeccion vertical mejorado
    suma_cols = binaria.sum(axis=0)
    
    # Umbral adaptativo basado en el maximo
    umbral_col = suma_cols.max() * 0.1
    
    # Encontrar segmentos
    en_char = False
    segmentos = []
    inicio = 0
    
    # Agregar padding para evitar caracteres cortados
    padding = int(ancho * 0.02)
    
    for col, val in enumerate(suma_cols):
        if val > umbral_col and not en_char:
            en_char = True
            inicio = max(0, col - padding)
        elif val <= umbral_col and en_char:
            en_char = False
            fin = min(ancho, col + padding)
            if (fin - inicio) > 5:
                segmentos.append((inicio, fin))
    
    if en_char:
        segmentos.append((inicio, ancho))
    
    # Filtrar segmentos por tamaño minimo
    segmentos = [seg for seg in segmentos if (seg[1] - seg[0]) > 3]
    
    # Extraer y normalizar caracteres
    chars_imgs = []
    for (x1, x2) in segmentos:
        recorte = binaria[:, x1:x2]
        
        # Mantener proporcion al redimensionar
        alto_recorte, ancho_recorte = recorte.shape
        if ancho_recorte > alto_recorte:
            # Caracter mas ancho que alto
            recorte = cv2.resize(recorte, (28, 28), interpolation=cv2.INTER_AREA)
        else:
            # Caracter mas alto que ancho
            recorte = cv2.resize(recorte, (28, 28), interpolation=cv2.INTER_AREA)
        
        # Normalizar para CNN
        char_img = recorte.astype(np.float32) / 255.0
        chars_imgs.append(char_img)
    
    if debug and chars_imgs:
        for i, c in enumerate(chars_imgs[:10]):
            cv2.imshow(f"Char {i+1}", c)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    return chars_imgs

# ─────────────────────────────────────────────
# 4. TESSERACT OCR
# ─────────────────────────────────────────────

class OCRTesseract:
    @staticmethod
    def reconocer_placa(region):
        """Reconoce la placa usando Tesseract OCR"""
        try:
            alto, ancho = region.shape
            if alto < 50 or ancho < 150:
                factor = max(3, int(300 / ancho))
                nuevo_ancho = ancho * factor
                nuevo_alto = alto * factor
                region = cv2.resize(region, (nuevo_ancho, nuevo_alto), interpolation=cv2.INTER_CUBIC)
                print(f"    Imagen escalada para OCR: {region.shape}")
            
            preprocesamientos = []
            
            # 1. Preprocesamiento estándar
            proc1 = PreprocesadorImagen.preprocesar_para_tesseract(region)
            preprocesamientos.append(proc1)
            
            # 2. Solo CLAHE + umbral
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
            clahe_img = clahe.apply(region)
            _, proc2 = cv2.threshold(clahe_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            preprocesamientos.append(proc2)
            
            # 3. Imagen original con ecualización
            eq = cv2.equalizeHist(region)
            _, proc3 = cv2.threshold(eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            preprocesamientos.append(proc3)
            
            # 4. Invertir colores (por si la placa es oscura)
            proc4 = cv2.bitwise_not(proc1)
            preprocesamientos.append(proc4)
            
            # 5. Filtro de mediana + umbral
            median = cv2.medianBlur(region, 3)
            _, proc5 = cv2.threshold(median, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            preprocesamientos.append(proc5)
            
            # Configuraciones de Tesseract
            configs = [
                r'--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
                r'--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
                r'--oem 3 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
                r'--oem 3 --psm 13 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
            ]
            
            # Probar todas las combinaciones
            resultados = []
            for i, img_proc in enumerate(preprocesamientos[:3]):  # Usar solo los 3 primeros para velocidad
                for j, config in enumerate(configs[:2]):  # Usar solo 2 configuraciones
                    try:
                        img_pil = Image.fromarray(img_proc)
                        texto = pytesseract.image_to_string(img_pil, config=config)
                        texto = texto.upper().replace(" ", "").replace("\n", "").replace("-", "")
                        
                        # Buscar patrón de placa (4 dígitos + 3 letras)
                        patron = r'(\d{4})([A-Z]{3})'
                        match = re.search(patron, texto)
                        
                        if match:
                            digitos, letras = match.groups()
                            placa = f"{digitos}-{letras}"
                            resultados.append((placa, 7))
                            print(f"    OCR intento {i+1}-{j+1}: {placa}")
                        else:
                            # Buscar cualquier combinación de 7 caracteres
                            patron2 = r'([A-Z0-9]{7})'
                            match2 = re.search(patron2, texto)
                            if match2:
                                placa = match2.group(1)
                                if len(placa) >= 7:
                                    placa_formateada = formatear_placa(placa[:7])
                                    resultados.append((placa_formateada, 7))
                                    print(f"    OCR intento {i+1}-{j+1}: {placa_formateada}")
                    except Exception as e:
                        continue
            
            # Si hay resultados, tomar el mejor
            if resultados:
                # Ordenar por longitud (priorizar 7 caracteres)
                resultados.sort(key=lambda x: x[1], reverse=True)
                mejor_placa = resultados[0][0]
                print(f"   OCR seleccionado: {mejor_placa}")
                return mejor_placa
            
            # Si todo falla, intentar con la imagen original
            try:
                config_final = r'--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
                img_pil = Image.fromarray(region)
                texto = pytesseract.image_to_string(img_pil, config=config_final)
                texto = texto.upper().replace(" ", "").replace("\n", "").replace("-", "")
                
                patron = r'(\d{4})([A-Z]{3})'
                match = re.search(patron, texto)
                if match:
                    digitos, letras = match.groups()
                    placa = f"{digitos}-{letras}"
                    print(f"   OCR (fallback): {placa}")
                    return placa
            except:
                pass
            
            return None
            
        except Exception as e:
            print(f"  Error en OCR: {e}")
            return None

# ─────────────────────────────────────────────
# 5. FORMATEAR RESULTADO
# ─────────────────────────────────────────────

def formatear_placa(texto):
    """Formatea el texto de la placa"""
    CORRECCIONES_DIGITO = {"O":"0", "I":"1", "S":"5", "B":"8", "Z":"2"}
    CORRECCIONES_LETRA = {"0":"O", "1":"I", "5":"S", "8":"B"}
    
    texto = texto.upper().replace("-", "").replace(" ", "")
    
    if len(texto) >= 7:
        digitos = "".join(CORRECCIONES_DIGITO.get(c, c) for c in texto[:4])
        letras = "".join(CORRECCIONES_LETRA.get(c, c) for c in texto[4:7])
        return f"{digitos}-{letras}"
    return texto

# ─────────────────────────────────────────────
# 6. MODO ENTRENAR
# ─────────────────────────────────────────────

ETIQUETAS_JSON = "etiquetas.json"
EXTENSIONES = ("*.png", "*.jpg", "*.jpeg", "*.JPG", "*.PNG", "*.JPEG")

def cargar_etiquetas():
    if os.path.exists(ETIQUETAS_JSON):
        with open(ETIQUETAS_JSON) as f:
            return json.load(f)
    return {}

def guardar_etiquetas(etiquetas):
    with open(ETIQUETAS_JSON, "w") as f:
        json.dump(etiquetas, f, indent=2)

def pedir_etiqueta(nombre_archivo, chars_detectados):
    print(f"\n  Imagen: {nombre_archivo}")
    print(f"  Chars detectados: {len(chars_detectados)}")
    texto = input("  ¿Que dice la placa? (ej: 2345ABC o 2345-ABC, Enter=saltar): ").strip()
    return texto

def modo_entrenar_con_ocr(carpeta="pics", epocas=50, modelo_ruta="modelo_placa_cnn.h5"):
    """Entrena el modelo CNN usando Tesseract OCR para generar etiquetas automaticamente"""
    print("=" * 55)
    print(f"  MODO ENTRENAMIENTO CON OCR — carpeta: {carpeta}/")
    print("=" * 55)
    
    if not os.path.isdir(carpeta):
        print(f"No existe la carpeta '{carpeta}/'")
        sys.exit(1)
    
    # Buscar imagenes
    imagenes = []
    for ext in EXTENSIONES:
        imagenes += glob.glob(os.path.join(carpeta, ext))
    imagenes = sorted(set(imagenes))
    
    if not imagenes:
        print(f"No hay imagenes en '{carpeta}/'")
        sys.exit(1)
    
    print(f"Imagenes encontradas: {len(imagenes)}\n")
    
    CLASES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    clase_idx = {c: i for i, c in enumerate(CLASES)}
    
    X_total, Y_total = [], []
    procesadas = 0
    fallos_ocr = 0
    sin_caracteres = 0
    
    for ruta in imagenes:
        nombre = os.path.basename(ruta)
        
        try:
            img_color, img_gris = cargar_imagen(ruta)
        except Exception as e:
            print(f"  Error cargando {nombre}: {e}")
            continue
        
        # Detectar region de la placa
        region = detectar_region_placa_mejorado(img_gris, img_color, debug=False)
        
        # Verificar si se detecto una region valida
        if region is None or region.size == 0:
            print(f"  {nombre}: No se detecto region de placa, omitiendo.")
            sin_caracteres += 1
            continue
        
        # Usar OCR para leer la placa COMPLETA
        print(f"  {nombre}: Leyendo mediante OCR...")
        texto_placa = OCRTesseract.reconocer_placa(region)
        
        if not texto_placa:
            # print(f"  {nombre}: OCR fallo, omitiendo imagen.")
            fallos_ocr += 1
            continue
        else:
            print(f"  {nombre}: detectado -> {texto_placa}")
        
        # Segmentar caracteres de la region de la placa
        chars = segmentar_caracteres_mejorado(region, debug=False)
        
        if not chars or len(chars) < 4:
            print(f"  {nombre}: Solo {len(chars) if chars else 0} caracteres segmentados, omitiendo.")
            sin_caracteres += 1
            continue
        
        # Limpiar texto de la placa
        texto_limpio = texto_placa.replace("-", "").replace(" ", "").upper()
        
        # Verificar que el texto tenga al menos 7 caracteres
        if len(texto_limpio) < 7:
            print(f"  {nombre}: Texto muy corto: {texto_limpio}, omitiendo.")
            sin_caracteres += 1
            continue
        
        # Asociar cada caracter segmentado con su etiqueta
        n_chars = min(len(chars), len(texto_limpio))
        chars_validos_tmp = []
        labels_validos_tmp = []
        
        for i in range(n_chars):
            c = texto_limpio[i]
            if c not in clase_idx:
                print(f"  {nombre}: Caracter no soportado: {c}")
                continue
            chars_validos_tmp.append(chars[i])
            labels_validos_tmp.append(clase_idx[c])
        
        if len(chars_validos_tmp) >= 7:
            X_total.extend(chars_validos_tmp)
            Y_total.extend(labels_validos_tmp)
            procesadas += 1
            print(f"  {nombre}: {len(chars_validos_tmp)} caracteres validos agregados.")
        else:
            print(f"  {nombre}: Solo {len(chars_validos_tmp)} caracteres validos, omitiendo.")
    
    print(f"\n  Placas procesadas: {procesadas}")
    print(f"  Fallos de OCR: {fallos_ocr}")
    print(f"  Sin caracteres suficientes: {sin_caracteres}")
    print(f"  Muestras de chars: {len(X_total)}")
    print(f"  Clases unicas encontradas: {len(set(Y_total))}")
    
    if len(X_total) < 10:
        print("Muy pocas muestras. Se necesitan al menos 10 caracteres para entrenar.")
        print("Revisa que las imagenes tengan placas visibles y legibles.")
        sys.exit(1)
    
    # Convertir y normalizar
    X = np.array(X_total, dtype=np.float32)
    Y = np.array(Y_total, dtype=np.int32)
    
    # Normalizar todas las imagenes
    X_limpio = []
    for img in X:
        if len(img.shape) == 3:
            img = img.squeeze()
        if img.shape != (28, 28):
            img = cv2.resize(img, (28, 28))
        X_limpio.append(img.flatten())
    X = np.array(X_limpio, dtype=np.float32)
    
    # Aumentacion de datos
    print("\n  Aplicando aumentacion de datos...")
    X_aug, Y_aug = [X], [Y]
    
    # Ruido gaussiano (x2)
    for _ in range(2):
        ruido = X + np.random.normal(0, 0.04, X.shape)
        X_aug.append(np.clip(ruido, 0, 1))
        Y_aug.append(Y)
    
    # Rotacion ligera
    for angulo in [-7, -3, 3, 7]:
        X_rot = []
        for img in X:
            img_2d = img.reshape(28, 28)
            M = cv2.getRotationMatrix2D((14, 14), angulo, 1.0)
            rot = cv2.warpAffine(img_2d, M, (28, 28))
            X_rot.append(rot.flatten())
        X_aug.append(np.array(X_rot, dtype=np.float32))
        Y_aug.append(Y)
    
    # Desplazamiento horizontal y vertical
    for dx, dy in [(2, 0), (-2, 0), (0, 2), (0, -2)]:
        X_shift = []
        for img in X:
            img_2d = img.reshape(28, 28)
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            shifted = cv2.warpAffine(img_2d, M, (28, 28))
            X_shift.append(shifted.flatten())
        X_aug.append(np.array(X_shift, dtype=np.float32))
        Y_aug.append(Y)
    
    # Variacion de brillo (oscurecer y aclarar)
    for factor in [0.75, 0.85, 1.15, 1.25]:
        X_aug.append(np.clip(X * factor, 0, 1))
        Y_aug.append(Y)
    
    X = np.vstack(X_aug)
    Y = np.concatenate(Y_aug)
    print(f"  Total tras aumentacion: {len(X)} muestras")
    
    # Entrenar CNN
    cnn = CNNPlaca()
    
    # Ofrecer fine-tuning si ya existe un modelo
    if os.path.exists(modelo_ruta):
        resp = input(f"\n  Ya existe {modelo_ruta}. ¿Continuar entrenando sobre el? (s/n): ").strip().lower()
        if resp == "s":
            cnn.cargar(modelo_ruta)
        else:
            cnn.construir_modelo()
    else:
        cnn.construir_modelo()
    
    print(f"\n  Entrenando {epocas} epocas...")
    cnn.entrenar(X, Y, epocas=epocas)
    cnn.guardar(modelo_ruta)
    print("\nEntrenamiento completado.")

def modo_entrenar(carpeta="pics", epocas=50, modelo_ruta="modelo_placa_cnn.h5"):
    """Entrena el modelo CNN con las imagenes de la carpeta"""
    print("=" * 55)
    print(f"  MODO ENTRENAMIENTO CNN — carpeta: {carpeta}/")
    print("=" * 55)
    
    if not os.path.isdir(carpeta):
        print(f"No existe la carpeta '{carpeta}/'. Creala y pon tus fotos ahi.")
        sys.exit(1)
    
    # Buscar imagenes
    imagenes = []
    for ext in EXTENSIONES:
        imagenes += glob.glob(os.path.join(carpeta, ext))
    imagenes = sorted(set(imagenes))
    
    if not imagenes:
        print(f" No hay imagenes en '{carpeta}/'. Pon fotos .png/.jpg/.jpeg ahi.")
        sys.exit(1)
    
    print(f"  Imagenes encontradas: {len(imagenes)}\n")
    
    etiquetas = cargar_etiquetas()
    CLASES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    clase_idx = {c: i for i, c in enumerate(CLASES)}
    
    X_total, Y_total = [], []
    procesadas = 0
    
    for ruta in imagenes:
        nombre = os.path.basename(ruta)
        
        try:
            img_color, img_gris = cargar_imagen(ruta)
        except Exception as e:
            print(f" Error cargando {nombre}: {e}")
            continue
        
        region = detectar_region_placa_mejorado(img_gris, img_color, debug=False)
        chars = segmentar_caracteres_mejorado(region, debug=False)
        
        if not chars:
            print(f"{nombre}: no se detectaron caracteres, saltando.")
            continue
        
        # Usar etiqueta guardada o pedir al usuario
        if nombre in etiquetas:
            texto_placa = etiquetas[nombre]
            print(f" {nombre} → {texto_placa} (guardada)")
        else:
            cv2.imshow(f"Placa: {nombre}", img_color)
            cv2.waitKey(300)
            texto_placa = pedir_etiqueta(nombre, chars)
            cv2.destroyAllWindows()
            
            if not texto_placa:
                print(f"  — {nombre}: saltada.")
                continue
            
            texto_placa = texto_placa.upper().replace("-", "").replace(" ", "")
            etiquetas[nombre] = texto_placa
            guardar_etiquetas(etiquetas)
        
        # Asociar caracteres
        texto_limpio = texto_placa.replace("-", "").replace(" ", "")
        n_chars = min(len(chars), len(texto_limpio))
        
        for i in range(n_chars):
            c = texto_limpio[i].upper()
            if c not in clase_idx:
                continue
            X_total.append(chars[i])
            Y_total.append(clase_idx[c])
        
        procesadas += 1
    
    print(f"\n  Placas procesadas: {procesadas}")
    print(f"  Muestras de chars: {len(X_total)}")
    
    if len(X_total) < 10:
        print("Muy pocas muestras para entrenar. Agrega mas fotos a pics/")
        sys.exit(1)
    
    X = np.array(X_total, dtype=np.float32)
    Y = np.array(Y_total, dtype=np.int32)
    
    # Aumentacion de datos avanzada
    print("\n  Aplicando aumentacion de datos...")
    print("\n  Aplicando aumentacion de datos...")
    
    # Primero, asegurar que todas las imágenes tengan la misma forma (28, 28)
    X_limpio = []
    for img in X:
        if len(img.shape) == 3:
            img = img.squeeze()  # Eliminar dimensión de canal
        if img.shape != (28, 28):
            img = cv2.resize(img, (28, 28))
        X_limpio.append(img.flatten())
    
    X = np.array(X_limpio, dtype=np.float32)
    print(f"  Forma normalizada de X: {X.shape}")
    
    X_aug, Y_aug = [X], [Y]
    
    # Ruido gaussiano
    print("  - Añadiendo ruido gaussiano...")
    for _ in range(2):
        ruido = X + np.random.normal(0, 0.03, X.shape)
        X_aug.append(np.clip(ruido, 0, 1))
        Y_aug.append(Y)
    
    # Rotación ligera
    print("  - Aplicando rotación...")
    for angulo in [-5, 5]:
        X_rot = []
        for img in X:
            # Asegurar que sea 2D
            img_2d = img.reshape(28, 28) if len(img.shape) == 1 else img
            if len(img_2d.shape) == 3:
                img_2d = img_2d.squeeze()
            
            M = cv2.getRotationMatrix2D((14, 14), angulo, 1.0)
            rot = cv2.warpAffine(img_2d, M, (28, 28))
            X_rot.append(rot.flatten())
        X_aug.append(np.array(X_rot, dtype=np.float32))
        Y_aug.append(Y)
    
    # Desplazamiento horizontal y vertical
    print("  - Aplicando desplazamiento...")
    for dx, dy in [(2, 0), (-2, 0), (0, 2), (0, -2)]:
        X_shift = []
        for img in X:
            img_2d = img.reshape(28, 28) if len(img.shape) == 1 else img
            if len(img_2d.shape) == 3:
                img_2d = img_2d.squeeze()
            
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            shifted = cv2.warpAffine(img_2d, M, (28, 28))
            X_shift.append(shifted.flatten())
        X_aug.append(np.array(X_shift, dtype=np.float32))
        Y_aug.append(Y)
    
    # Combinar todos los datos
    X = np.vstack(X_aug)
    Y = np.concatenate(Y_aug)
    print(f"  Total tras aumentacion: {len(X)} muestras")
    print(f"  Nueva forma de X: {X.shape}")
    
    # Crear y entrenar CNN
    cnn = CNNPlaca()
    
    # Intentar cargar modelo existente para fine-tuning
    if os.path.exists(modelo_ruta):
        resp = input(f"\n  Ya existe {modelo_ruta}. ¿Continuar entrenando sobre el? (s/n): ").strip().lower()
        if resp == "s":
            cnn.cargar(modelo_ruta)
        else:
            cnn.construir_modelo()
    else:
        cnn.construir_modelo()
    
    print(f"\n  Entrenando {epocas} epocas...")
    cnn.entrenar(X, Y, epocas=epocas)
    cnn.guardar(modelo_ruta)
    print("\n Entrenamiento completado.")

# ─────────────────────────────────────────────
# 7. MODO LEER
# ─────────────────────────────────────────────

def modo_leer(ruta_imagen, modelo_ruta="modelo_placa_cnn.h5", 
              debug=False, usar_ocr=False):
    """Lee una placa usando CNN y/o Tesseract OCR"""
    
    print(f"\nLeyendo: {ruta_imagen}")
    
    # Cargar imagen
    img_color, img_gris = cargar_imagen(ruta_imagen)
    
    # Detectar region de la placa
    region = detectar_region_placa_mejorado(img_gris, img_color, debug=debug)
    
    if usar_ocr:
        # Usar Tesseract OCR
        resultado = OCRTesseract.reconocer_placa(region)
        if resultado:
            print(f"\n PLACA RECONOCIDA (OCR): {resultado}\n")
            return resultado
    
    # Usar CNN
    if not os.path.exists(modelo_ruta):
        print(f" No existe el modelo '{modelo_ruta}'.")
        print("  Primero entrena con: python3 lector_cnn.py entrenar")
        return None
    
    # Segmentar caracteres
    chars = segmentar_caracteres_mejorado(region, debug=debug)
    print(f"  Caracteres detectados: {len(chars)}")
    
    if not chars:
        print(" No se detectaron caracteres.")
        return None
    
    # Cargar modelo CNN
    cnn = CNNPlaca()
    if not cnn.cargar(modelo_ruta):
        return None
    
    # Predecir
    X = np.array(chars, dtype=np.float32)
    clases = cnn.predecir_clase(X)
    texto = "".join(clases)
    resultado = formatear_placa(texto)
    
    print(f"\n PLACA RECONOCIDA (CNN): {resultado}\n")
    return resultado

# ─────────────────────────────────────────────
# 8. MODO RECONOCER MULTIPLES PLACAS
# ─────────────────────────────────────────────

def modo_batch(carpeta="pics", modelo_ruta="modelo_placa_cnn.h5", usar_ocr=False):
    """Reconoce placas en todas las imagenes de una carpeta"""
    print("=" * 55)
    print(f"  MODO BATCH — carpeta: {carpeta}/")
    print("=" * 55)
    
    if not os.path.isdir(carpeta):
        print(f" No existe la carpeta '{carpeta}/'.")
        return
    
    imagenes = []
    for ext in EXTENSIONES:
        imagenes += glob.glob(os.path.join(carpeta, ext))
    imagenes = sorted(set(imagenes))
    
    if not imagenes:
        print(f" No hay imagenes en '{carpeta}/'.")
        return
    
    resultados = {}
    for ruta in imagenes:
        nombre = os.path.basename(ruta)
        try:
            resultado = modo_leer(ruta, modelo_ruta, debug=False, usar_ocr=usar_ocr)
            if resultado:
                resultados[nombre] = resultado
        except Exception as e:
            print(f"   Error con {nombre}: {e}")
    
    print("\n" + "=" * 55)
    print("  RESULTADOS:")
    print("=" * 55)
    for nombre, placa in resultados.items():
        print(f"  {nombre}: {placa}")

# ─────────────────────────────────────────────
# 9. PUNTO DE ENTRADA
# ─────────────────────────────────────────────

def ayuda():
    print("""
Uso:
  python Lector_CNN.py entrenar                        # entrena CNN con pics/ (OCR activado por defecto)
  python Lector_CNN.py entrenar --epocas 300           # especificar epocas (default: 200)
  python Lector_CNN.py entrenar --no-ocr               # etiquetado manual sin OCR
  python Lector_CNN.py leer foto.jpg                   # lee con CNN
  python Lector_CNN.py leer foto.jpg --ocr             # lee con Tesseract OCR
  python Lector_CNN.py leer foto.jpg --debug
  python Lector_CNN.py batch                           # procesa todas las imagenes en pics/
  python Lector_CNN.py batch --ocr                     # batch con Tesseract

La carpeta pics/ debe tener fotos .png/.jpg/.jpeg de placas bolivianas (DDDD-LLL).
Necesitas al menos ~10 fotos con placas legibles para entrenar.
""")

if __name__ == "__main__":
    args = sys.argv[1:]
    
    if not args or args[0] in ("-h", "--help", "ayuda"):
        ayuda()
        sys.exit(0)
    
    comando = args[0].lower()
    
    if comando == "entrenar":
        epocas = 200  # minimo 200 epocas por defecto
        # OCR es el modo por defecto; --no-ocr para etiquetado manual
        usar_ocr = "--no-ocr" not in args
        if "--epocas" in args:
            idx = args.index("--epocas")
            epocas = int(args[idx+1])
        
        if usar_ocr:
            modo_entrenar_con_ocr(carpeta="pics", epocas=epocas)
        else:
            modo_entrenar(carpeta="pics", epocas=epocas)
    
    elif comando == "leer":
        if len(args) < 2:
            print(" Falta la ruta de la imagen.")
            print("  Ejemplo: python3 lector_placas_bolivia_v2.py leer foto.jpg")
            sys.exit(1)
        debug = "--debug" in args
        usar_ocr = "--ocr" in args
        modo_leer(args[1], debug=debug, usar_ocr=usar_ocr)
    
    elif comando == "batch":
        usar_ocr = "--ocr" in args
        modo_batch(usar_ocr=usar_ocr)
    
    else:
        print(f"Comando desconocido: '{comando}'")
        ayuda()
        sys.exit(1)