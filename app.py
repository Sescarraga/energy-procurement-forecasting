from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title='Compras de energía', layout='wide')
st.caption('ENERGÍA   /   PRUEBA TEMPORAL   ·   DATOS SINTÉTICOS')
st.title('Precios por producto')
st.write('Compara las predicciones con los precios simulados. Cada punto es un producto. Los valores se expresan en COP/kWh.')
datos = pd.read_csv(Path(__file__).with_name('predicciones.csv'),parse_dates=['aviso'])
a,b,c = st.columns(3)
modelo = a.selectbox('Estimación',['Lasso','TabNet','Último cierre'])
mercado = b.selectbox('Mercado',['Todos','A','B','Sin dato'])
plazo = c.selectbox('Duración',['Todas','Hasta 1 año','1 a 3 años','Más de 3 años'])
if mercado!='Todos':
    datos = datos[datos.mercado==mercado]
if plazo!='Todas':
    datos = datos[datos.plazo==plazo]
if datos.empty:
    st.info('Sin productos para esta combinación. Prueba otro plazo o mercado.')
    st.stop()
datos = datos.copy()
datos['Error'] = datos[modelo]-datos.precio
datos['Error absoluto'] = datos.Error.abs()
for col,nombre,valor in zip(st.columns(4),['Productos','MAE','Sesgo medio','Error absoluto · P90'],
        [len(datos),datos['Error absoluto'].mean(),datos.Error.mean(),datos['Error absoluto'].quantile(.9)]):
    col.metric(nombre,str(valor) if nombre=='Productos' else f'{valor:.2f}')
if len(datos)<10:
    st.caption('Hay menos de diez productos. Interpreta estos indicadores con cautela.')
puntos = datos.melt(id_vars=['producto','aviso','mercado'],value_vars=['precio',modelo],
                    var_name='serie',value_name='COP/kWh')
puntos['serie'] = puntos.serie.replace({'precio':'Precio simulado'})
fig = px.scatter(puntos,x='aviso',y='COP/kWh',color='serie',symbol='serie',
                 hover_data=['producto','mercado'],color_discrete_sequence=['#008675','#cd437e'],
                 labels={'aviso':'Publicación del aviso','serie':''})
fig.update_layout(legend_orientation='h',legend_y=1.12,height=365,margin=dict(t=35,b=10))
st.plotly_chart(fig,width='stretch')
st.subheader('Productos con mayor error absoluto')
columnas = ['producto','aviso','mercado','plazo','precio',modelo,'Error','Error absoluto']
detalle = datos[columnas].sort_values('Error absoluto',ascending=False)
st.dataframe(detalle.round(2),hide_index=True,width='stretch')
st.download_button('Descargar selección',detalle.to_csv(index=False),'seleccion.csv','text/csv')
st.caption('Un error positivo indica sobreestimación. Las cifras pertenecen a una simulación independiente del piloto con CHEC.')
