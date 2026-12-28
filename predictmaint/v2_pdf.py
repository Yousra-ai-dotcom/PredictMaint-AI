"""Printable evidence report generated from actual snapshot predictions."""
from io import BytesIO
from datetime import datetime,timezone
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from xml.sax.saxutils import escape

def report_pdf(rows,model,subset,source,warning,critical):
    buf=BytesIO()
    doc=SimpleDocTemplate(buf,pagesize=A4,title="PredictMaint AI - Rapport de maintenance",leftMargin=36,rightMargin=36,topMargin=36,bottomMargin=36)
    styles=getSampleStyleSheet()
    safe=lambda v:escape(str(v))
    critical_count=sum(r["status"]=="Critical" for r in rows)
    story=[Paragraph("PredictMaint AI / Rapport de maintenance",styles["Title"]),
           Paragraph(f"Dataset : {safe(subset)} | Modele : {safe(model)}",styles["Heading2"]),
           Paragraph(f"Source : {safe(source)} | Export UTC : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}",styles["Normal"]),
           Spacer(1,12),Paragraph(f"{len(rows)} moteurs / {critical_count} critiques / seuil critique {critical:g} cycles / vigilance {warning:g} cycles",styles["Normal"]),
           Paragraph("Prototype de recherche sur donnees simulees. Les alertes ne sont pas des probabilites de panne.",styles["Normal"]),Spacer(1,14)]
    table=[["Moteur","Cycle","RUL estimee","Etat","Anomalie"]]
    for r in sorted(rows,key=lambda x:x["rul"]):
        table.append([str(r["engine_id"]),str(r["cycle"]),f'{r["rul"]:.2f}',r["status"],"Oui" if r["anomaly"] else "Non"])
    t=Table(table,repeatRows=1,colWidths=[70,70,100,100,90])
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#153449")),("TEXTCOLOR",(0,0),(-1,0),colors.white),
                            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#EDF5F7")]),
                            ("BOTTOMPADDING",(0,0),(-1,-1),6),("TOPPADDING",(0,0),(-1,-1),6),
                            ("FONTSIZE",(0,0),(-1,-1),9)]))
    story.append(t); doc.build(story)
    return buf.getvalue()
