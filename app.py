from flask import Flask, render_template, request, jsonify, send_file
import sqlite3
from datetime import datetime, timedelta
import os
from werkzeug.utils import secure_filename
import base64
import io
import csv

# Importar el lector de placas real
from Lector_CNN import modo_leer

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

os.makedirs('uploads', exist_ok=True)

# ========== BASE DE DATOS ==========
def init_db():
    conn = sqlite3.connect('base_datos.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS transacciones (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            placa TEXT NOT NULL,
            estacion TEXT NOT NULL,
            fecha_hora DATETIME NOT NULL,
            litros REAL NOT NULL
        )
    ''')
    
    # Verificar si hay datos de prueba
    c.execute("SELECT COUNT(*) FROM transacciones")
    if c.fetchone()[0] == 0:
        datos_prueba = [
            ('ABC-123', 'Estacion Norte', '2026-06-15 07:30:00', 25.0),
            ('XYZ-789', 'Estacion Sur', '2026-06-15 08:15:00', 30.0),
            ('DEF-456', 'Estacion Centro', '2026-06-15 09:00:00', 20.0),
            ('ABC-123', 'Estacion Centro', '2026-06-14 10:00:00', 15.0),
            ('GHI-789', 'Estacion Norte', '2026-06-14 14:30:00', 40.0),
            ('JKL-012', 'Estacion Sur', '2026-06-13 16:45:00', 35.0),
            ('ABC-123', 'Estacion Sur', '2026-06-12 11:20:00', 28.0),
            ('MNO-345', 'Estacion Centro', '2026-06-11 09:15:00', 22.0),
        ]
        c.executemany(
            'INSERT INTO transacciones (placa, estacion, fecha_hora, litros) VALUES (?, ?, ?, ?)',
            datos_prueba
        )
    conn.commit()
    conn.close()

def verificar_placa(placa):
    """Consulta si la placa compro en las ultimas 24 horas"""
    conn = sqlite3.connect('base_datos.db')
    c = conn.cursor()
    
    hace_24h = datetime.now() - timedelta(hours=24)
    
    c.execute('''
        SELECT placa, estacion, fecha_hora, litros 
        FROM transacciones 
        WHERE placa = ? AND fecha_hora > ?
        ORDER BY fecha_hora DESC
    ''', (placa, hace_24h.strftime('%Y-%m-%d %H:%M:%S')))
    
    resultados = c.fetchall()
    conn.close()
    return resultados

def registrar_compra(placa, estacion="Estacion Actual", litros=20.0):
    """Registra una nueva compra en la base de datos"""
    conn = sqlite3.connect('base_datos.db')
    c = conn.cursor()
    ahora = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    c.execute(
        'INSERT INTO transacciones (placa, estacion, fecha_hora, litros) VALUES (?, ?, ?, ?)',
        (placa, estacion, ahora, litros)
    )
    conn.commit()
    conn.close()

def obtener_historial(filtro=None):
    """Obtiene todo el historial de transacciones"""
    conn = sqlite3.connect('base_datos.db')
    c = conn.cursor()
    
    if filtro:
        c.execute('''
            SELECT id, placa, estacion, fecha_hora, litros 
            FROM transacciones 
            WHERE placa LIKE ? 
            ORDER BY fecha_hora DESC
        ''', (f'%{filtro}%',))
    else:
        c.execute('''
            SELECT id, placa, estacion, fecha_hora, litros 
            FROM transacciones 
            ORDER BY fecha_hora DESC
        ''')
    
    resultados = c.fetchall()
    conn.close()
    return resultados

def obtener_historial_placa(placa):
    """Obtiene el historial completo de una placa"""
    conn = sqlite3.connect('base_datos.db')
    c = conn.cursor()
    c.execute('''
        SELECT id, placa, estacion, fecha_hora, litros 
        FROM transacciones 
        WHERE placa = ? 
        ORDER BY fecha_hora DESC
    ''', (placa,))
    resultados = c.fetchall()
    conn.close()
    return resultados

def obtener_estadisticas():
    """Obtiene estadisticas del sistema"""
    conn = sqlite3.connect('base_datos.db')
    c = conn.cursor()
    
    stats = {}
    
    # Total de placas unicas
    c.execute('SELECT COUNT(DISTINCT placa) FROM transacciones')
    stats['total_placas'] = c.fetchone()[0]
    
    # Total de litros
    c.execute('SELECT SUM(litros) FROM transacciones')
    stats['total_litros'] = c.fetchone()[0] or 0
    
    # Total de compras
    c.execute('SELECT COUNT(*) FROM transacciones')
    stats['total_compras'] = c.fetchone()[0]
    
    # Compras en ultimas 24h
    hace_24h = datetime.now() - timedelta(hours=24)
    c.execute('SELECT COUNT(*) FROM transacciones WHERE fecha_hora > ?', 
              (hace_24h.strftime('%Y-%m-%d %H:%M:%S'),))
    stats['compras_24h'] = c.fetchone()[0]
    
    # Top 5 placas
    c.execute('''
        SELECT placa, COUNT(*) as total 
        FROM transacciones 
        GROUP BY placa 
        ORDER BY total DESC 
        LIMIT 5
    ''')
    stats['top_placas'] = [{'placa': row[0], 'total': row[1]} for row in c.fetchall()]
    
    # Compras por estacion
    c.execute('''
        SELECT estacion, SUM(litros) as total_litros 
        FROM transacciones 
        GROUP BY estacion 
        ORDER BY total_litros DESC
    ''')
    stats['estaciones'] = [{'estacion': row[0], 'total_litros': row[1]} for row in c.fetchall()]
    
    conn.close()
    return stats

# ========== RUTAS ==========
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/procesar', methods=['POST'])
def procesar_imagen():
    if 'imagen' not in request.files:
        return jsonify({'error': 'No se envio imagen'}), 400
    
    file = request.files['imagen']
    if file.filename == '':
        return jsonify({'error': 'Archivo vacio'}), 400
    
    # Guardar imagen
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    # Convertir a base64
    with open(filepath, 'rb') as f:
        img_base64 = base64.b64encode(f.read()).decode('utf-8')
    
    # ==========================================
    # LECTOR REAL DE PLACA (CNN + OCR)
    # ==========================================
    
    # Intentar primero con CNN, luego con OCR si falla
    placa_detectada = modo_leer(filepath, debug=False, usar_ocr=False)
    
    if not placa_detectada:
        # Fallback: intentar con OCR (Tesseract)
        placa_detectada = modo_leer(filepath, debug=False, usar_ocr=True)
    
    if not placa_detectada:
        return jsonify({'error': 'No se pudo detectar la placa en la imagen'}), 422
    
    # Consultar base de datos
    compras_previas = verificar_placa(placa_detectada)
    
    # Determinar estado
    aprobado = len(compras_previas) == 0
    
    return jsonify({
        'placa': placa_detectada,
        'aprobado': aprobado,
        'imagen_base64': img_base64,
        'compras_previas': [
            {
                'estacion': c[1],
                'fecha_hora': c[2],
                'litros': c[3]
            } for c in compras_previas
        ]
    })

@app.route('/registrar', methods=['POST'])
def registrar():
    data = request.get_json()
    placa = data.get('placa')
    
    if placa:
        registrar_compra(placa)
        return jsonify({'success': True, 'mensaje': f'✅ Compra registrada para {placa}'})
    
    return jsonify({'error': 'Placa no proporcionada'}), 400

# ========== NUEVAS RUTAS API ==========

@app.route('/api/historial')
def api_historial():
    """API para obtener todo el historial"""
    filtro = request.args.get('filtro', '')
    historial = obtener_historial(filtro)
    return jsonify([
        {
            'id': row[0],
            'placa': row[1],
            'estacion': row[2],
            'fecha_hora': row[3],
            'litros': row[4]
        } for row in historial
    ])

@app.route('/api/historial/placa/<placa>')
def api_historial_placa(placa):
    """API para obtener historial de una placa especifica"""
    historial = obtener_historial_placa(placa)
    return jsonify([
        {
            'id': row[0],
            'placa': row[1],
            'estacion': row[2],
            'fecha_hora': row[3],
            'litros': row[4]
        } for row in historial
    ])

@app.route('/api/estadisticas')
def api_estadisticas():
    """API para obtener estadisticas"""
    return jsonify(obtener_estadisticas())

if __name__ == '__main__':
    init_db()
    app.run(debug=True, port=5000)