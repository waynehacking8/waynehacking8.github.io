# Overview map of the FDE posts. Writes fde_map.html in the current directory:
# screenshot it at 1600x1000 in ego-browser to make docs/assets/blog/fde/fde_map.png.
F='<meta charset="utf-8"><link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;800&family=Noto+Sans+TC:wght@400;500;700&display=swap" rel="stylesheet"><style>body{margin:0}svg{display:block;font-family:Inter,"Noto Sans TC",sans-serif}</style>'
def t(x,y,s,size=20,fill="#111",w=400,a="start",ls=0):
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{fill}" text-anchor="{a}" letter-spacing="{ls}">{s}</text>'
def save(n,bg,body):
    open(n+".html","w").write(f'{F}<svg width="1600" height="1000" viewBox="0 0 1600 1000"><rect width="1600" height="1000" fill="{bg}"/>{body}</svg>')
ST=["Prioritize","Discover & design","Build & prove","Go live","Sustain"]
# C: climb to the summit
b='<defs><linearGradient id="s" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#faf1dc"/><stop offset="1" stop-color="#f5e8c9"/></linearGradient></defs><rect width="1600" height="1000" fill="url(#s)"/>'
b+='<circle cx="1290" cy="230" r="70" fill="#f8dfa0" stroke="#c8962e" stroke-width="2"/>'
b+='<path d="M0 720 L330 520 L620 700 L1080 250 L1600 760 V1000 H0Z" fill="#f2e2bd" stroke="#d0b375" stroke-width="2"/><path d="M0 830 C300 720 520 860 800 800 S1300 720 1600 850 V1000 H0Z" fill="#ebe7c3" stroke="#b9b370" stroke-width="2"/>'
P=[(260,790),(620,700),(760,575),(900,435),(1080,250)]
b+='<path d="M'+" L".join(f"{x} {y}" for x,y in P)+'" fill="none" stroke="#8a7454" stroke-width="4" stroke-dasharray="2 12" stroke-linecap="round"/>'
for i,((x,y),e) in enumerate(zip(P,ST)):
    b+=f'<circle cx="{x}" cy="{y}" r="24" fill="#7a3a0c"/>'+t(x,y+7,str(i+1),19,"#faf1dc",800,"middle")
    dx,dy,an=(40,28,"start") if i==1 else (-40,-18,"end")
    b+=t(x+dx,y+dy+10,e,28,"#7a3a0c",600,an)
b+='<path d="M1080 225 V150 L1150 170 L1080 192" fill="#f6dcc6" stroke="#B14A30" stroke-width="3"/>'
b+=t(80,120,"The FDE climb",60,"#3a2c1c",800,"start",-1)+t(82,165,"The summit: the customer runs it without you",24,"#6b5840")
b+=t(80,905,"BASE CAMP",15,"#565417",600,"start",2)+t(80,945,"0  Foundations",24,"#3a2c1c",600)
b+=t(1520,905,"Backbone: Anthropic FDE method, 5 phases, 13 steps (Sticha, 2026)",17,"#6b5840",400,"end")
b+=t(1520,945,"Appendix",24,"#3a2c1c",600,"end")+t(1520,975,"Product feedback and mentoring",17,"#6b5840",400,"end")
save("fde_map","#faf1dc",b)
