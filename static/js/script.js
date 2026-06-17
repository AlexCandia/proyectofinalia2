// ============================================
// SISTEMA DE CONTROL DE COMBUSTIBLE - SCRIPT
// ============================================

// ===== VARIABLES GLOBALES =====
let imagenFile = null;
let placaActual = null;
let historialCompleto = [];

// ===== ELEMENTOS DOM =====
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const uploadPlaceholder = document.getElementById('uploadPlaceholder');
const preview = document.getElementById('preview');
const btnProcesar = document.getElementById('btnProcesar');
const estadoCarga = document.getElementById('estadoCarga');
const resultadoCard = document.getElementById('resultadoCard');
const btnRegistrar = document.getElementById('btnRegistrar');
const btnLimpiarUpload = document.getElementById('btnLimpiarUpload');
const btnLimpiarResultado = document.getElementById('btnLimpiarResultado');
const btnVerHistorial = document.getElementById('btnVerHistorial');
const placaNumero = document.getElementById('placaNumero');

// ===== FUNCIÓN: FECHA ACTUAL =====
function actualizarFecha() {
    const ahora = new Date();
    const opciones = { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric', hour: '2-digit', minute: '2-digit' };
    document.getElementById('fechaActual').textContent = ahora.toLocaleDateString('es-ES', opciones);
}
actualizarFecha();
setInterval(actualizarFecha, 60000);

// ===== FUNCIÓN: TABS =====
document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', function() {
        // Remover active de todos
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
        
        // Activar este
        this.classList.add('active');
        const tabId = this.dataset.tab;
        document.getElementById(`tab-${tabId}`).classList.add('active');
        
        // Cargar datos según tab
        if (tabId === 'historial') cargarHistorial();
        if (tabId === 'estadisticas') cargarEstadisticas();
    });
});

// ===== 1. UPLOAD DE IMAGEN =====
uploadArea.addEventListener('click', () => fileInput.click());

uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.style.borderColor = '#2c7cb0';
    uploadArea.style.background = '#f0f7fe';
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.style.borderColor = '#8ba0b8';
    uploadArea.style.background = '#f7f9fc';
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.style.borderColor = '#8ba0b8';
    uploadArea.style.background = '#f7f9fc';
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) cargarImagen(file);
});

fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) cargarImagen(file);
});

function cargarImagen(file) {
    imagenFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
        preview.src = e.target.result;
        preview.classList.remove('preview-oculto');
        uploadPlaceholder.style.display = 'none';
        btnProcesar.disabled = false;
    };
    reader.readAsDataURL(file);
}

btnLimpiarUpload.addEventListener('click', () => {
    imagenFile = null;
    fileInput.value = '';
    preview.classList.add('preview-oculto');
    uploadPlaceholder.style.display = 'block';
    btnProcesar.disabled = true;
});

// ===== 2. PROCESAR IMAGEN =====
btnProcesar.addEventListener('click', async () => {
    if (!imagenFile) return;
    
    btnProcesar.style.display = 'none';
    estadoCarga.style.display = 'block';
    resultadoCard.style.display = 'none';
    
    const formData = new FormData();
    formData.append('imagen', imagenFile);
    
    try {
        const response = await fetch('/procesar', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.error) {
            alert('Error: ' + data.error);
            resetearProcesamiento();
            return;
        }
        
        estadoCarga.style.display = 'none';
        btnProcesar.style.display = 'block';
        mostrarResultados(data);
        
    } catch (error) {
        alert('Error al procesar la imagen: ' + error.message);
        resetearProcesamiento();
    }
});

function resetearProcesamiento() {
    estadoCarga.style.display = 'none';
    btnProcesar.style.display = 'block';
}

// ===== 3. MOSTRAR RESULTADOS =====
function mostrarResultados(data) {
    resultadoCard.style.display = 'block';
    placaActual = data.placa;
    
    // Placa
    placaNumero.textContent = data.placa;
    
    // Imagen
    document.getElementById('imagenResultado').src = 
        `data:image/jpeg;base64,${data.imagen_base64}`;
    
    // Estado
    const iconoEstado = document.getElementById('iconoEstado');
    const textoEstado = document.getElementById('textoEstado');
    const estadoVerificacion = document.getElementById('estadoVerificacion');
    
    if (data.aprobado) {
        iconoEstado.textContent = '✅';
        textoEstado.textContent = 'APROBADO - Puede comprar combustible';
        textoEstado.style.color = '#2f6b47';
        btnRegistrar.style.display = 'block';
        btnVerHistorial.style.display = 'block';
        estadoVerificacion.className = 'estado-verificacion aprobado';
    } else {
        iconoEstado.textContent = '❌';
        textoEstado.textContent = 'RECHAZADO - Ya compró en las últimas 24 horas';
        textoEstado.style.color = '#b9544a';
        btnRegistrar.style.display = 'none';
        btnVerHistorial.style.display = 'block';
        estadoVerificacion.className = 'estado-verificacion rechazado';
    }
    
    // Compras previas
    const listaCompras = document.getElementById('listaCompras');
    if (data.compras_previas && data.compras_previas.length > 0) {
        listaCompras.innerHTML = data.compras_previas.map(compra => `
            <div class="compra-item">
                <p><strong>📍 Estación:</strong> ${compra.estacion}</p>
                <p><strong>🕐 Fecha:</strong> ${compra.fecha_hora}</p>
                <p><strong>⛽ Litros:</strong> ${compra.litros} L</p>
            </div>
        `).join('');
    } else {
        listaCompras.innerHTML = '<p style="color: #2f6b47; font-weight: 600;">✅ Sin compras previas en las últimas 24 horas</p>';
    }
    
    // Scroll a resultados
    resultadoCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// ===== 4. REGISTRAR COMPRA =====
btnRegistrar.addEventListener('click', async () => {
    const placa = placaNumero.textContent;
    if (!placa || placa === '---') return;
    
    try {
        const response = await fetch('/registrar', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ placa: placa })
        });
        
        const data = await response.json();
        alert(data.mensaje || '✅ Compra registrada exitosamente');
        btnRegistrar.style.display = 'none';
        btnRegistrar.textContent = '✅ Compra Registrada';
        btnRegistrar.style.background = '#8ba0b8';
        btnRegistrar.style.cursor = 'default';
        
        // Actualizar estadísticas si está visible
        if (document.getElementById('tab-estadisticas').classList.contains('active')) {
            cargarEstadisticas();
        }
        
    } catch (error) {
        alert('Error al registrar: ' + error.message);
    }
});

// ===== 5. VER HISTORIAL COMPLETO =====
btnVerHistorial.addEventListener('click', () => {
    const placa = placaNumero.textContent;
    if (!placa || placa === '---') return;
    
    // Cambiar a tab de búsqueda
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
    document.querySelector('[data-tab="busqueda"]').classList.add('active');
    document.getElementById('tab-busqueda').classList.add('active');
    
    // Buscar la placa
    document.getElementById('busquedaPlaca').value = placa;
    buscarPlaca(placa);
});

// ===== 6. LIMPIAR RESULTADO =====
btnLimpiarResultado.addEventListener('click', () => {
    resultadoCard.style.display = 'none';
    resultadoCard.className = 'card resultado-card';
    placaActual = null;
    placaNumero.textContent = '---';
    btnRegistrar.style.display = 'none';
    btnRegistrar.textContent = '✅ Registrar Compra';
    btnRegistrar.style.background = '#2f6b47';
    btnRegistrar.style.cursor = 'pointer';
    window.scrollTo({ top: 0, behavior: 'smooth' });
});

// ===== 7. HISTORIAL =====
async function cargarHistorial(filtro = '') {
    const tbody = document.getElementById('cuerpoHistorial');
    tbody.innerHTML = '<tr><td colspan="6" class="texto-info">Cargando historial...</td></tr>';
    
    try {
        const url = filtro ? `/api/historial?filtro=${encodeURIComponent(filtro)}` : '/api/historial';
        const response = await fetch(url);
        const data = await response.json();
        
        historialCompleto = data;
        
        if (data.length === 0) {
            tbody.innerHTML = '<tr><td colspan="6" class="texto-info">No hay registros disponibles</td></tr>';
            return;
        }
        
        tbody.innerHTML = data.map(row => `
            <tr>
                <td>#${row.id}</td>
                <td><strong>${row.placa}</strong></td>
                <td>${row.estacion}</td>
                <td>${row.fecha_hora}</td>
                <td>${row.litros} L</td>
                <td>
                    <button class="btn-accion-tabla btn-ver-placa" onclick="verPlaca('${row.placa}')">
                        <i class="fas fa-eye"></i> Ver
                    </button>
                </td>
            </tr>
        `).join('');
        
    } catch (error) {
        tbody.innerHTML = `<tr><td colspan="6" class="texto-info">Error al cargar: ${error.message}</td></tr>`;
    }
}

// Función global para ver placa desde el historial
window.verPlaca = function(placa) {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
    document.querySelector('[data-tab="busqueda"]').classList.add('active');
    document.getElementById('tab-busqueda').classList.add('active');
    document.getElementById('busquedaPlaca').value = placa;
    buscarPlaca(placa);
};

// Filtro de historial
document.getElementById('filtroHistorial').addEventListener('input', (e) => {
    const filtro = e.target.value.trim();
    cargarHistorial(filtro);
});

document.getElementById('btnRefrescarHistorial').addEventListener('click', () => {
    const filtro = document.getElementById('filtroHistorial').value.trim();
    cargarHistorial(filtro);
});

// Descargar CSV
document.getElementById('btnDescargarCSV').addEventListener('click', async () => {
    try {
        const response = await fetch('/api/historial');
        const data = await response.json();
        
        if (data.length === 0) {
            alert('No hay datos para descargar');
            return;
        }
        
        let csv = 'ID,Placa,Estación,Fecha/Hora,Litros\n';
        data.forEach(row => {
            csv += `${row.id},${row.placa},${row.estacion},${row.fecha_hora},${row.litros}\n`;
        });
        
        const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
        const link = document.createElement('a');
        link.href = URL.createObjectURL(blob);
        link.download = `historial_${new Date().toISOString().slice(0,10)}.csv`;
        link.click();
        URL.revokeObjectURL(link.href);
        
    } catch (error) {
        alert('Error al descargar CSV: ' + error.message);
    }
});

// ===== 8. ESTADÍSTICAS =====
async function cargarEstadisticas() {
    try {
        const response = await fetch('/api/estadisticas');
        const data = await response.json();
        
        // Stats
        document.getElementById('totalPlacas').textContent = data.total_placas || 0;
        document.getElementById('totalLitros').textContent = data.total_litros || 0;
        document.getElementById('totalCompras').textContent = data.total_compras || 0;
        document.getElementById('compras24h').textContent = data.compras_24h || 0;
        
        // Top placas
        const topContainer = document.getElementById('topPlacasContainer');
        if (data.top_placas && data.top_placas.length > 0) {
            topContainer.innerHTML = data.top_placas.map((item, index) => `
                <div class="top-item">
                    <span>
                        ${index + 1}. <span class="top-placa">${item.placa}</span>
                    </span>
                    <span class="top-cantidad">${item.total} compras</span>
                </div>
            `).join('');
        } else {
            topContainer.innerHTML = '<p class="texto-info">No hay datos suficientes</p>';
        }
        
        // Estaciones
        const estacionesContainer = document.getElementById('estacionesContainer');
        if (data.estaciones && data.estaciones.length > 0) {
            estacionesContainer.innerHTML = data.estaciones.map(item => `
                <div class="estacion-item">
                    <span class="estacion-nombre">📍 ${item.estacion}</span>
                    <span class="estacion-litros">${item.total_litros} L</span>
                </div>
            `).join('');
        } else {
            estacionesContainer.innerHTML = '<p class="texto-info">No hay datos de estaciones</p>';
        }
        
    } catch (error) {
        console.error('Error cargando estadísticas:', error);
    }
}

// ===== 9. BÚSQUEDA =====
document.getElementById('btnBuscar').addEventListener('click', () => {
    const placa = document.getElementById('busquedaPlaca').value.trim().toUpperCase();
    if (placa) buscarPlaca(placa);
});

document.getElementById('busquedaPlaca').addEventListener('keypress', (e) => {
    if (e.key === 'Enter') {
        document.getElementById('btnBuscar').click();
    }
});

async function buscarPlaca(placa) {
    const container = document.getElementById('resultadoBusqueda');
    container.innerHTML = '<p class="texto-info">Buscando historial...</p>';
    
    try {
        const response = await fetch(`/api/historial/placa/${encodeURIComponent(placa)}`);
        const data = await response.json();
        
        if (data.length === 0) {
            container.innerHTML = `
                <div class="card" style="background: #fef9f0; border-color: #e8dcc8;">
                    <p style="color: #8b6b4d; font-weight: 500; text-align: center;">
                        <i class="fas fa-info-circle"></i> No se encontraron registros para la placa <strong>${placa}</strong>
                    </p>
                </div>
            `;
            return;
        }
        
        let html = `
            <div class="card" style="background: #f0f7fe; border-color: var(--primary-light);">
                <h3 style="color: var(--primary);">
                    <i class="fas fa-id-card"></i> Historial de ${placa}
                    <span style="font-size: 0.8rem; font-weight: 400; color: var(--gray-600);">
                        (${data.length} registros)
                    </span>
                </h3>
                <div style="max-height: 400px; overflow-y: auto;">
        `;
        
        data.forEach(row => {
            html += `
                <div class="compra-item" style="border-left-color: var(--primary-light);">
                    <p><strong>📍 Estación:</strong> ${row.estacion}</p>
                    <p><strong>🕐 Fecha:</strong> ${row.fecha_hora}</p>
                    <p><strong>⛽ Litros:</strong> ${row.litros} L</p>
                </div>
            `;
        });
        
        html += `
                </div>
                <div style="margin-top: 12px; text-align: center; font-size: 0.8rem; color: var(--gray-600);">
                    <i class="fas fa-gas-pump"></i> Total: ${data.reduce((sum, r) => sum + r.litros, 0).toFixed(1)} litros
                </div>
            </div>
        `;
        
        container.innerHTML = html;
        
    } catch (error) {
        container.innerHTML = `<p class="texto-info">Error: ${error.message}</p>`;
    }
}

// ===== INICIALIZAR =====
// Cargar historial al inicio (oculto)
cargarHistorial();

// ===== 10. REGISTRAR COMPRA MANUAL (desde historial) =====
// Añadir funcionalidad para registrar desde el historial
document.addEventListener('click', (e) => {
    if (e.target.closest('.btn-registrar-manual')) {
        const placa = e.target.closest('.btn-registrar-manual').dataset.placa;
        if (placa && confirm(`¿Registrar compra para ${placa}?`)) {
            fetch('/registrar', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ placa: placa })
            })
            .then(r => r.json())
            .then(data => {
                alert(data.mensaje || '✅ Compra registrada');
                cargarHistorial(document.getElementById('filtroHistorial').value.trim());
            })
            .catch(err => alert('Error: ' + err.message));
        }
    }
});