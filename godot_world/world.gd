extends Node3D
var rng = RandomNumberGenerator.new()
var cam:Camera3D
var stage:Node3D
var shader:Shader
var mats={}
var theme=0
var stone:String
var wood:String
var trim:String
var metal="354153"
var glow="ffcb77"
var palette=Vector3.ONE
var jitter_seed=0
var jitter_amt=0.0
var base={}
var design=0
const FACET=0.3
var facet_amt=FACET
var outline:ShaderMaterial
const THEMES=[
    {},
    {"duo":.85,"duo_dark":Vector3(.02,.35,.75),"duo_light":Vector3(1.,.15,.75),"sat":1.4,"contrast":1.25,"ambient":.2,"lw":.9,"atm_cold":Vector3(.09,.02,.18),"atm_warm":Vector3(.18,.03,.2),"glow_color":Vector3(.3,1.,.95)},
    {"mult":Vector3(1.05,.98,1.06),"sat":.5,"contrast":.78,"lift":.3,"lift_color":Vector3(1.,.92,.96),"atm_cold":Vector3(.82,.83,.93),"atm_warm":Vector3(.95,.84,.86),"glow_color":Vector3(1.,.97,.85)},
    {"sat":0.,"contrast":1.6,"ambient":.34,"lw":.85,"lift":.04,"atm_cold":Vector3(.2,.2,.21),"atm_warm":Vector3(.26,.25,.24),"glow_color":Vector3(1.,1.,1.)},
    {"mult":Vector3(1.18,.78,.56),"sat":1.4,"contrast":1.15,"atm_cold":Vector3(.72,.32,.3),"atm_warm":Vector3(.95,.5,.28),"glow_color":Vector3(1.,.9,.45)},
]
const DEFAULTS={"lw":.62,"duo":0.,"duo_dark":Vector3.ZERO,"duo_light":Vector3.ONE,"steps":0,"ambient":.39,"mult":Vector3.ONE,"sat":1.,"contrast":1.,"lift":0.,"lift_color":Vector3.ONE,
    "atm_cold":Vector3(.16,.223,.31),"atm_warm":Vector3(.73,.55,.34),"fog_k":.022,"glow_color":Vector3(-1.,-1.,-1.)}
const SHADES=[{"steps":0,"width":0.},{"steps":2,"width":0.,"cel":true},{"steps":2,"width":.075,"cel":true}]
const FOGS=[.0,.022,.11]
func set_style(t:int,sh:int,f:int):
    var u=DEFAULTS.duplicate()
    for k in THEMES[t]:u[k]=THEMES[t][k]
    u["steps"]=SHADES[sh]["steps"]
    if SHADES[sh].get("cel",false):
        u["ambient"]=u["ambient"]*.6
        u["lw"]=u["lw"]*1.5
        u["sat"]=u["sat"]*1.2
    u["fog_k"]=FOGS[f]
    u["flat_shade"]=1 if design==0 else 0
    u["facet"]=facet_amt if design==0 else 0.
    for m in mats.values():
        for k in u:m.set_shader_parameter(k,u[k])
    outline.set_shader_parameter("width",SHADES[sh]["width"])

func mat(color:String,role:int,lit:bool):
    var tag=color+str(role)+str(lit)
    if mats.has(tag):return mats[tag]
    var m=ShaderMaterial.new()
    m.shader=shader
    m.set_shader_parameter("pigment",Color(color))
    base[tag]=[Color(color),lit]
    m.set_shader_parameter("kind",role)
    m.set_shader_parameter("luminous",lit)
    if not lit:m.next_pass=outline
    mats[tag]=m
    return m

var wob=RandomNumberGenerator.new()
func put(mesh:Mesh,p:Vector3,c:String,k:int,lit=false):
    var obj=MeshInstance3D.new()
    obj.mesh=mesh
    obj.position=p
    if design==1 and k!=0:
        obj.rotation=Vector3(wob.randf_range(-.2,.2),wob.randf_range(-.35,.35),wob.randf_range(-.2,.2))
        obj.scale=Vector3(wob.randf_range(.85,1.2),wob.randf_range(.8,1.35),wob.randf_range(.85,1.2))
    obj.material_override=mat(c,k,lit)
    stage.add_child(obj)
    return obj

func box(x,y,z,w,h,d,c,k=1,lit=false):
    if design==2 and k!=0 and max(w,max(h,d))<6.:
        var s=SphereMesh.new()
        s.radius=.5
        s.height=1.
        s.radial_segments=24
        s.rings=12
        var o=put(s,Vector3(x,y,z),c,k,lit)
        o.scale=Vector3(w,h,d)*1.12
        return o
    var dm=[w,h,d]
    var srt=dm.duplicate()
    srt.sort()
    if design==2 and k!=0 and srt[2]>=6. and srt[1]<1.5:
        var cp=CapsuleMesh.new()
        cp.radius=srt[1]*.55
        cp.height=max(srt[2],cp.radius*2.+.01)
        cp.radial_segments=24
        cp.rings=6
        var oc=put(cp,Vector3(x,y,z),c,k,lit)
        if w==srt[2]:oc.rotation.z=PI/2
        elif d==srt[2]:oc.rotation.x=PI/2
        return oc
    var b=BoxMesh.new()
    b.size=Vector3(w,h,d)
    return put(b,Vector3(x,y,z),c,k,lit)
func cone(x,y,z,r,h,t,c,k=1,lit=false,sides=12):
    var b=CylinderMesh.new()
    b.radial_segments=[sides,5,32][design]
    b.rings=1
    b.bottom_radius=r
    b.top_radius=t
    b.height=h
    return put(b,Vector3(x,y,z),c,k,lit)
func orb(x,y,z,r,c,k=2,lit=false):
    var b=SphereMesh.new()
    b.radius=r
    b.height=2*r
    b.radial_segments=[12,5,32][design]
    b.rings=[6,2,16][design]
    return put(b,Vector3(x,y,z),c,k,lit)
func rand(a,b):return rng.randf_range(a,b)
func barrel(x,z):
    cone(x,.49,z,.39,.98,.39,wood,2)
    for h in [.14,.77,.97]:cone(x,h,z,.401,.057,.401,metal,2)
func lightpost(x,z,h):
    cone(x,h/2,z,.11,h,.055,metal,2)
    cone(x,.22,z,.27,.44,.17,metal,2)
    cone(x,h,z,.21,.13,.31,metal,2)
    cone(x,h+.31,z,.19,.51,.25,glow,2,true,6)
    cone(x,h+.69,z,.35,.24,.07,metal,2,false,6)
    orb(x,h+.86,z,.065,trim)
func crate(x,z,s):
    box(x,s*.5,z,s,s,s,wood,2)
    for j in [-1,1]:
        box(x,s*(.5+j*.43),z+s*.51,s,.1,.06,trim,2)
        box(x+j*s*.43,s*.5,z+s*.51,.1,s,.065,trim,2)
    var plank=box(x,s*.5,z+s*.52,.09,s*1.18,.045,trim,2)
    plank.rotation.z=.785
func city():
    box(0,-.13,-8,70,.26,85,"444958",0)
    for j in range(13):
        box(0,.01,8-j*3,.1,.02,1.45,"e1b66a",0)
    for side in [-1,1]:
        box(side*5,.09,-9,3.6,.2,60,"9896a1",0)
        for i in range(8):
            var z=7-i*5.4
            var h=rand(5.,17.)
            var x=side*rand(7.1,8.)
            box(x,h*.5,z,5,h,5.2,["626977","435267","82695e","747781"][i%4])
            for f in int(h/2):
                for w in range(3):
                    var on=rng.randf()<.36
                    box(x-side*2.52,1.1+f*2,z+(w-1)*1.45,.09,1.1,1.15,glow if on else "263443",1,on)
                box(x-side*2.56,f*2+.2,z,.17,.13,5.2,metal)
            if i%2==0:lightpost(side*3.7,z,3.25)
            else:
                var v=side*2.2
                box(v,.56,z,1.65,.66,3.5,["925444","4f8187","bf8850"][i%3],2)
                box(v,1.08,z,1.45,.53,1.98,"314654",2)
                box(v,1.38,z,1.47,.1,2.02,metal,2)
                for s in [-1,1]:
                    box(v+s*.55,.64,z+1.77,.35,.16,.06,glow,2,true)
                    for dx in [-.84,.84]:
                        cone(v+dx,.35,z+s*1.07,.34,.19,.34,"202330",2).rotation.z=1.5708
    box(0,7,-32,23,14,4,"69768b")
    for i in 4:box(0,3+i*2.4,-29.98,19,.6,.1,metal)
func village():
    box(0,-.12,-9,65,.24,80,"929464",0)
    for i in 28:
        box(rand(-.38,.38),.02,8-i*1.18,rand(4.,5.2),.07,1.12,"ad9672",0).rotation.y=rand(-.08,.08)
    for s in [-1,1]:
        for i in 6:
            var z=5.-i*5.9
            var x=s*rand(5.3,6.8)
            box(x,1.65,z,4.5,3.3,4.9,"cfb280")
            cone(x,4.36,z,4.15,2.66,0.,["834835","4d7062","5b566b"][i%3],1,false,4).rotation.y=.7854
            box(x+.83,4.85,z-.7,.56,2.15,.55,stone)
            for dz in [-2.33,0,2.33]:
                box(x-s*2.27,1.65,z+dz,.15,3.3,.17,wood)
            for y in [.26,2.78,3.18]:box(x-s*2.29,y,z,.14,.19,5.05,wood)
            for pos in [-1.18,1.18]:
                box(x-s*2.32,1.76,z+pos,.06,1.12,.92,glow,1,true)
                box(x-s*2.4,1.76,z+pos,.1,1.14,.08,wood)
            if i%2:barrel(s*2.31,z)
            else:crate(s*2.25,z,.94)
            lightpost(s*2.89,z-1.4,2.15)
    cone(0,4,-23,2.6,8.,2.4,stone)
    cone(0,10.3,-23,3.3,5,0.,metal)
func room():
    box(0,-.12,-6,14,.24,35,"885c42",0)
    box(0,6,-6,14,.25,35,"75503b")
    for i in 22:box(0,.01,8-i*1.21,14,.02,.026,wood,0)
    for s in [-1,1]:
        box(s*6,3,-6,.25,6,35,"695141")
        for i in 7:
            var z=6-i*3.8
            box(s*5.28,2.45,z,1.22,4.9,3.72,wood)
            for j in range(5):
                box(s*4.53,.54+j*.85,z,1.,.12,3.7,trim)
                for n in range(8):
                    var h=rand(.45,.74)
                    box(s*4.42,.61+j*.85+h*.5,z+(n-3.5)*.41,.59,h,.36,["734638","305860","713242","99865e","566649"][rng.randi()%5])
            box(s*4.34,2.54,z-1.86,.55,5.08,.22,trim)
            if i%2:
                box(s*2.76,1.,z,1.82,.17,2.62,trim,2)
                for a in [-.67,.67]:
                    for c in [-1.,1.]:box(s*2.76+a,.5,z+c,.14,1,.14,wood,2)
                cone(s*2.76,1.4,z,.09,.68,.08,metal,2)
                cone(s*2.76,1.81,z,.44,.52,.25,glow,2,true)
                for j in range(3):box(s*2.5,1.17+j*.145,z+.77,.68,.115,.47,["642936","455a48","886044"][j],2).rotation.y=j*.17
    box(0,3,-17,14,6,.3,stone)
    for i in range(-2,3):box(i*1.18,3.7,-16.78,.97,3.44,.2,"ffc28f",1,true)
    box(0,.032,-5,2.8,.045,28,"83374a",0)
    for i in range(7):box(0,5.72,6-i*4,12,.33,.4,wood)
func station():
    box(0,-.18,-12,14,.36,50,"445969",0)
    box(0,6.25,-12,14,.3,50,"526273")
    for i in 14:
        var z=7-i*2.94
        box(0,.01,z,8,.02,.06,"253045",0)
        box(0,6,z,12,.38,.21,"243752")
        box(0,5.76,z,3.42,.055,.19,"6efbff",1,true)
        for s in [-1,1]:
            box(s*5.32,3,z,.3,6,3.0,"607b91")
            box(s*4.91,3,z,.65,6,.28,metal)
            box(s*4.5,3,z,.13,3.4,.15,"76eeff",1,true)
            box(s*4.63,.62,z,1.,1.,2.82,"293445")
            box(s*2.2,.025,z,.08,.03,2.46,"a5eff0",0)
            if (i+s)%3==0:
                cone(s*2.58,.78,z,.75,1.56,.63,stone,2,false,8)
                for y in [.19,1.,1.48]:cone(s*2.58,y,z,.77,.09,.77,"64e4e1" if y==1. else metal,2,y==1.,8)
                orb(s*2.58,1.89,z,.41,trim)
    box(0,3,-29,12,6,.28,metal)
    box(0,2.42,-28.81,3.39,4.84,.08,"58c4e3",1,true)
func forest():
    box(0,-.17,-12,82,.34,80,"495d3b",0)
    for j in 45:
        var z=10.-j*.88
        var x=sin(z*.28)*.8
        box(x,.007,z,3.47,.032,1.01,"937550",0).rotation.y=rand(-.1,.1)
        for side in [-1,1]:
            var xx=x+side*rand(1.6,3.45)
            var r=rand(.23,.82)
            var rock=orb(xx,.08,z,r,["697267","625e54","546550"][j%3])
            rock.scale=Vector3(1.32,rand(.4,1.),.86)
            if j%3==1:
                for k in range(3):
                    cone(xx+k*.21,.32,z,.09,.68,.02,"789451",1,false,5).rotation.z=rand(-.6,.6)
    for j in 108:
        var x=rand(3.38,18.)*(-1 if j%2 else 1)
        var z=rand(-34.,9.)
        var h=rand(4.,13.)
        cone(x,h*.35,z,.36,h*.73,.16,"543c2b",1,false,8)
        for l in range(3):
            cone(x,h*(.49+.19*l),z,h*(.24-.046*l),h*.51,0.,["254a3e","325c46","476943"][l],1,false,9)
    for i in range(5):
        var x=sin(i*1.7)*.7
        for s in [-1,1]:
            cone(x+s*1.83,.82,3-i*6,.1,1.64,.1,wood,2)
            orb(x+s*1.83,1.68,3-i*6,.21,glow)
            box(x+s*1.83,1.32,3-i*6,.15,.18,.84,trim,2)
    for j in range(5):cone(-14+j*7,4,-35,10,16,0.,"394b52",1,false,8)
func castle():
    box(0,-.15,-10,28,.3,48,"494559",0)
    for i in 18:
        var z=7-i*2
        for c in range(-2,3):box(c*2.21,.01,z,2.17,.04,1.965,["585269","59576c"][(i+c+2)%2],0)
    box(0,.05,-8,2.8,.045,31,"712338",0)
    for i in range(7):
        var z=5-i*5.
        for s in [-1,1]:
            var x=5.5*s
            box(8*s,6,z,.58,12,5.,stone)
            cone(x,4,z,.59,8,.5,stone,1,false,8)
            for h in [.25,.67,6.86,7.33]:cone(x,h,z,.83,.35,.78,trim,1,false,8)
            box(x*.53,8.34,z,.58,6.74,.77,stone).rotation.z=.99*s
            for k in [-1,0,1]:
                box(7.66*s,5,z+1.19+k*.58,.19,4.8,.43,["803849","576ab4","ac7b55"][k+1],1,true)
            if i%2:
                cone(3.51*s,.96,z,.24,1.91,.13,metal,2)
                cone(3.51*s,1.96,z,.25,.56,.63,trim,2)
                var fire=orb(3.51*s,2.43,z,.33,glow,2,true)
                fire.scale.y=1.6
            else:
                box(3.47*s,.56,z,1.35,.85,2.63,wood,2)
                box(4.12*s,1.28,z,.24,1.13,2.65,wood,2)
    box(0,6,-24,17,12,.63,stone)
    for x in [-1,0,1]:
        box(x*1.31,5.21,-23.52,1.05,6,.23,"b35467" if x==0 else "626cb1",1,true)
    box(0,12.,-9,16,.42,38,"282336")
func dungeon():
    box(0,-.15,-14,14,.3,70,"38343a",0)
    box(0,4.6,-14,14,.4,70,"2a2730")
    for j in range(16):
        var z=8-j*3.2
        for sd in [-1,1]:
            box(4.6*sd,2.3,z,.9,4.6,.9,stone)
            box(5.6*sd,2.3,z-1.6,.4,4.6,2.3,"433d45")
            if j%2==0:
                cone(4.05*sd,2.1,z,.06,.5,.09,metal,2)
                var f=orb(4.05*sd,2.45,z,.14,glow,2,true)
                f.scale.y=1.5
            elif j%4==1:
                barrel(3.3*sd,z+rand(-.6,.6))
            else:
                crate(3.4*sd,z+rand(-.5,.5),rand(.6,.95))
        for k in range(3):
            box(rand(-2.,2.),.02,z+rand(-1.,1.),rand(.4,1.),.04,rand(.4,1.),["3f3b42","34313a","4a4448"][k],0).rotation.y=rand(0,3)
        if j%3==0:box(0,4.25,z,9.,.35,.5,wood)
    for x in [-1,0,1]:box(x*1.6,2.,-40,1.2,4.,.4,trim,1)
    box(0,2.2,-41,9,4.4,.6,"2f2b33")
func bazaar():
    box(0,-.12,-14,80,.24,80,"b0905c",0)
    for j in range(9):
        var z=7-j*4.4
        for sd in [-1,1]:
            var x=3.9*sd
            box(x,.55,z,1.6,1.1,2.8,wood,2)
            for k in range(3):
                orb(x+rand(-.5,.5),1.25,z-1.+k*.9,.22,["c9632e","d8b13c","7e9a3a"][(j+k)%3],2)
            cone(x+.8*sd,1.4,z+1.35,.05,2.8,.05,wood,2)
            cone(x-.8*sd,1.4,z-1.35,.05,2.8,.05,wood,2)
            var tent=box(x,2.85,z,2.1,.08,3.2,["a8462f","c58a2e","3e6f8a","8a3f66"][(j*2+(1 if sd>0 else 0))%4],1)
            tent.rotation.z=.18*sd
            box(x+2.6*sd,2.6,z,1.8,5.2,4.2,stone)
            if j%2==0:lightpost(x-1.3*sd,z+1.9,2.3)
        if j%3==1:crate(rand(-1.,1.),z,rand(.5,.8))
    for i in range(6):cone(-20+i*8,3,-38,4,6,2.,"9d7b52",1,false,10)
    box(0,8,-30,4,16,4,trim)
    orb(0,16.5,-30,2.2,"c7a873",1)
func harbor():
    box(0,-.7,-14,90,.1,90,"2e5566",0)
    box(0,-.1,-10,8,.2,60,"7a6a55",0)
    for j in 46:box(0,.005,8-j*1.3,7.8,.02,.08,"5e4c3a",0)
    for j in 12:
        var z=6-j*3.5
        for sd in [-1,1]:
            cone(3.6*sd,.3,z,.18,.6,.22,metal,2)
            if j%3==0:crate(2.6*sd,z+1,rand(.6,.9))
            elif j%3==1:barrel(2.8*sd,z+.8)
            if j%2==0:lightpost(3.4*sd,z-1.2,2.6)
    for i in 8:
        var x=(7+rand(0,4))*(-1 if i%2 else 1)
        var z=4-i*6
        box(x,-.25,z,2.2,.8,5,["8a3b2e","2f5d7a","c9b27a"][i%3],1)
        box(x,.55,z-.5,1.2,.9,1.6,"d8d2c0",1)
        cone(x,2.4,z,.06,4,.05,wood,1)
    for i in 6:
        box(-15+i*6,4,-40,5,8,4,stone,1)
        box(-15+i*6,8.3,-40,5.4,.6,4.4,trim,1)
    cone(12,6,-30,1.2,12,.8,"d9d4c8",1)
    orb(12,12.6,-30,.6,glow,1,true)
func snowpass():
    box(0,-.15,-12,80,.3,80,"d8dde3",0)
    for j in 40:
        var z=9-j*1.1
        box(sin(z*.2)*.6,.01,z,2.6,.02,1.05,"b9c1c9",0).rotation.y=rand(-.08,.08)
    for j in 90:
        var x=rand(3.2,18.)*(-1 if j%2 else 1)
        var z=rand(-34.,9.)
        var h=rand(3.,10.)
        cone(x,h*.3,z,.3,h*.6,.12,"4a3a2e",1,false,7)
        for l in range(3):cone(x,h*(.45+.2*l),z,h*(.26-.06*l),h*.45,0.,["2c4a3f","35574a","e6ecef"][l],1,false,9)
    for i in 4:
        for sd in [-1,1]:
            var x=5.6*sd
            var z=3-i*8+sd
            box(x,1.4,z,3.2,2.8,3.6,wood,1)
            box(x,3.05,z,3.7,.3,4.1,"eef2f5",1)
            box(x-1.62*sd,1.5,z,.05,.8,.9,glow,1,true)
            crate(x-2.4*sd,z+2.,rand(.5,.8))
    for j in 7:lightpost(2.1*(-1 if j%2 else 1),5-j*5,2.2)
    for j in 6:cone(-16+j*6.5,5,-38,9,14,0.,"c9d1d8",1,false,8)
func mine():
    box(0,-.15,-14,12,.3,70,"3a2f28",0)
    box(0,4.2,-14,12,.4,70,"2b231e")
    for sd in [-1,1]:box(.75*sd,.06,-14,.08,.08,66,metal,0)
    for j in 50:box(0,.02,9-j*1.3,2.1,.05,.22,wood,0)
    for j in 14:
        var z=8-j*3.3
        for sd in [-1,1]:
            box(3.2*sd,2,z,.3,4,.3,wood,1)
            for k in range(3):
                var r=orb(4.3*sd,rand(.4,3.6),z+rand(-1.5,1.5),rand(.6,1.2),["5a4a3e","4d4038","6a5646"][k],1)
                r.scale=Vector3(1.,rand(.7,1.3),1.4)
        box(0,3.9,z,6.6,.3,.3,wood,1)
        if j%2==0:
            cone(0,3.55,z,.03,.4,.03,metal,2)
            orb(0,3.25,z,.13,glow,2,true)
        if j%3==1:
            var x=rand(-1.,1.)*.2
            box(x,.55,z+1.,1.1,.7,1.6,metal,2)
            for k in range(3):orb(x+rand(-.3,.3),1.,z+1.+rand(-.5,.5),.22,["c8822e","8a6a3a","9b5a2a"][k],2)
    box(0,1,-41,6,2,.5,"ff7a2a",1,true)
func catacomb():
    box(0,-.15,-14,10,.3,70,"3b3530",0)
    box(0,3.7,-14,7,.2,70,"241f1c")
    for sd in [-1,1]:box(3.2*sd,1.8,-14,.3,3.6,70,"3a332e")
    for j in 15:
        var z=8-j*3.
        for sd in [-1,1]:
            box(2.7*sd,1.6,z,.45,3.2,.45,stone,1)
            for row in range(3):
                box(3.02*sd,.55+row*1.05,z+1.5,.12,.6,1.7,"171311",1)
                if rng.randf()<.7:orb(2.95*sd,.42+row*1.05,z+1.5+rand(-.4,.4),.13,"d9cfb6",2)
            if j%2==0:
                box(1.55*sd,.35,z+1.5,.85,.7,1.9,stone,2)
                box(1.55*sd,.74,z+1.5,.95,.1,2.,trim,2)
                cone(1.55*sd+rand(-.2,.2),.9,z+1.,.04,.22,.04,"efe6cf",2)
                orb(1.55*sd,1.05,z+1.,.04,glow,2,true)
            elif rng.randf()<.6:
                cone(1.9*sd,.35,z+1.2,.18,.7,.12,wood,2)
        box(0,3.35,z,5.9,.45,.5,stone,1)
    box(0,1.2,-41,2.,2.4,.4,"ffb860",1,true)
func greenhouse():
    box(0,-.15,-14,14,.3,70,"6f7a5e",0)
    box(0,.01,-14,2.2,.02,70,"b9ae95",0)
    for j in 15:
        var z=8-j*3.
        for sd in [-1,1]:
            box(4.6*sd,2.6,z,.12,5.2,.12,metal,1)
            box(2.3*sd,.35,z+1.5,1.4,.7,2.4,wood,2)
            for k in range(3):
                orb(2.3*sd+rand(-.4,.4),.9+rand(0,.3),z+1.5+rand(-.8,.8),rand(.3,.55),["4f8a3c","6aa24a","3f7a46"][k],2)
            if j%3==1:
                cone(1.3*sd,.25,z,.22,.5,.28,"b5653d",2)
                orb(1.3*sd,.75,z,.3,"5e9c48",2)
            if j%4==2:
                cone(3.6*sd,1.6,z+.5,.12,3.2,.08,wood,1)
                for k in range(4):orb(3.6*sd+rand(-.7,.7),3.3+rand(-.2,.3),z+.5+rand(-.7,.7),rand(.4,.7),"4c8f3e",2)
        box(0,5.2,z,9.3,.12,.12,metal,1)
        if j%2==0:orb(0,4.4,z,.16,glow,2,true)
    box(0,2.5,-41,9,5,.3,"cfe3df",1)
func ruins():
    box(0,-.15,-14,40,.3,70,"c9a877",0)
    for j in 8:
        var z=6-j*6.
        for sd in [-1,1]:
            var x=sd*rand(3.,4.2)
            if rng.randf()<.75:
                cone(x,1.8,z,.45,3.6,.45,stone,1,false,16)
                box(x,3.75,z,1.1,.3,1.1,trim,1)
            else:
                cone(x,.35,z,.5,.7,.45,stone,2,false,16)
                orb(x+.9*sd,.25,z+.6,.35,stone,2)
            if j%2==0:
                box(sd*7.,2.,z-3.,3.,4.,3.,stone,1)
                orb(sd*7.,4.,z-3.,1.45,trim,1)
            if rng.randf()<.5:orb(sd*rand(1.,2.2),.2,z+rand(-2.,2.),rand(.2,.45),"b08f62",2)
        if j%3==1:
            box(0,4.6,z,8.8,.6,.8,stone,1)
    orb(0,0,-36,9.,"b68f5e",1)
    box(0,1.,-20,.6,.6,.6,glow,2,true)
func sewer():
    box(0,-.6,-14,2.6,.3,70,"2f4a44",0)
    for sd in [-1,1]:
        box(2.3*sd,-.15,-14,2.,.3,70,stone,0)
        for q in range(14):box(3.6*sd,2.2,8.5-q*5.,.4,5.,5.,stone,1)
        for k in range(3):
            for q in range(14):
                var p=cone(3.1*sd,.6+k*.75,8.5-q*3.6,.16+k*.04,3.5,.16+k*.04,[metal,trim,"6e4b3a"][k],2,false,14)
                p.rotation.x=PI/2+p.rotation.x*.3
    for q in range(14):box(0,4.8,8.5-q*5.,7.6,.4,5.,stone,1)
    for j in 12:
        var z=7-j*4.
        box(0,4.3,z,7.2,.6,.5,trim,1)
        for sd in [-1,1]:
            box(3.25*sd,2.,z,.35,4.,.5,trim,1)
            if rng.randf()<.5:cone(2.4*sd,.4,z+rand(-1.,1.),.3,.8,.3,"5d4a3a",2,false,14)
            if rng.randf()<.4:box(2.2*sd,.3,z+1.5,.6,.6,.6,wood,2)
        if j%2==0:orb(0,3.8,z,.14,glow,2,true)
    box(0,2.,-41,7.6,4.6,.3,"2a2a2a",1)
func factory():
    box(0,-.15,-14,40,.3,70,"6a6a66",0)
    for j in 30:box(0,.005,8-j*1.9,1.2,.02,.12,"c9a53a",0)
    for j in 8:
        var z=6-j*6.
        for sd in [-1,1]:
            box(5.5*sd,3.5,z,.5,7.,.5,metal,1)
            if j%2==0:
                box(3.2*sd,.6,z-2.,1.8,1.2,2.6,"5f6e62",2)
                cone(3.2*sd,1.6,z-2.,.25,.9,.25,trim,2,false,14)
                box(3.2*sd,1.3,z-3.,1.4,.2,.2,"8a3b2e",2)
            else:
                cone(3.6*sd,1.4,z-1.,.9,2.8,.9,"7d8790",2,false,18)
                box(3.6*sd,2.9,z-1.,.3,.3,.3,trim,2)
            if rng.randf()<.5:crate(2.0*sd,z+rand(-1.,1.),rand(.5,.8))
        box(0,7.1,z,11.4,.5,.5,metal,1)
        var b=cone(0,5.6,z+3.,.12,11.,.12,trim,1,false,12)
        b.rotation.z=PI/2
        if j%2==0:orb(rand(-2.,2.),5.2,z,.18,glow,2,true)
    for sd in [-1,1]:box(1.6*sd,.45,-14,.9,.9,60,"3d3f42",2)
    box(0,4.,-40,12,8.,.4,stone,1)
    for i in 4:box(-4.5+i*3.,5.5,-39.7,1.6,1.,.1,glow,1,true)
func swamp():
    box(0,-.4,-14,90,.1,90,"2c3b2a",0)
    for j in 34:box(0,-.12+.02*sin(j),8-j*1.4,2.2,.12,1.,"6b5338",0)
    for j in 10:
        var z=6-j*4.8
        for sd in [-1,1]:
            var x=sd*rand(4.,7.)
            if j%3==0:
                for q in 4:cone(x+(q%2-.5)*1.6,.3,z+(q/2-.5)*1.6,.1,1.4,.1,wood,1,false,8)
                box(x,1.5,z,2.4,1.5,2.2,"5a4a36",1)
                cone(x,2.8,z,1.9,1.1,.05,"6d6a3a",1,false,4)
                orb(x-1.3*sd,1.4,z+.6,.12,glow,2,true)
            else:
                cone(x,1.6,z,.28,3.2,.12,"3f3428",1,false,10)
                var br=cone(x+.5*sd,2.6,z,.08,1.6,.04,"3f3428",1,false,8)
                br.rotation.z=-.8*sd
            for r in 3:cone(sd*rand(1.4,3.),.05,z+rand(-2.,2.),.03,rand(.8,1.6),.01,"7a8a4a",2,false,6)
            if rng.randf()<.5:orb(sd*rand(1.6,3.),-.2,z+rand(-1.,1.),rand(.3,.6),"4e5a3c",2)
        if j%2==1:lightpost(1.3,z,1.8)
    for i in 7:cone(-18+i*6,4,-42,.5,8,.2,"2f2a22",1,false,10)
func archive():
    box(0,-.12,-10,16,.24,46,"5d5a55",0)
    box(0,5.2,-10,16,.25,46,"3e3c3a")
    for sd in [-1,1]:box(7.6*sd,2.6,-10,.3,5.2,46,stone,1)
    box(0,2.6,-32.5,16,5.2,.3,stone,1)
    for j in 9:
        var z=7-j*4.2
        for sd in [-1,1]:
            var x=sd*4.2
            for lv in 4:box(x,.15+lv*1.1,z,1.,.08,3.2,wood,1)
            for e in [-1,1]:box(x+e*.45,2.,z,.08,4.2,.08,metal,1)
            for lv in 4:
                for q in 3:
                    if rng.randf()<.7:box(x+rand(-.2,.2),.45+lv*1.1,z-1.1+q*1.1,rand(.5,.8),rand(.35,.55),rand(.6,.9),["8a7a5a","6b5a44","a08f6a","5a4a3a"][q%4],2)
        if j%2==0:
            box(0,4.9,z,.3,.15,1.8,trim,1)
            orb(0,4.75,z,.16,glow,2,true)
        if rng.randf()<.5:crate(rand(-1.5,1.5),z+rand(-1.,1.),rand(.5,.8))
func canyon():
    box(0,-.15,-14,60,.3,80,"a0603c",0)
    for j in 12:
        var z=8-j*4.2
        for sd in [-1,1]:
            var x=sd*rand(5.,8.)
            orb(x,rand(1.,3.),z,rand(2.,3.4),stone,1)
            if rng.randf()<.6:orb(x+sd*2.5,rand(4.,6.5),z+rand(-1.,1.),rand(1.8,2.8),trim,1)
            if rng.randf()<.6:orb(sd*rand(1.8,3.2),.2,z+rand(-1.5,1.5),rand(.25,.6),"7a4a30",2)
            if rng.randf()<.35:cone(sd*rand(2.,3.5),.6,z+rand(-1.,1.),.18,1.2,.14,"5f7a3a",2,false,8)
        if j%3==1:
            box(0,.35,z,1.1,.7,.8,wood,2)
            cone(0,1.5,z,.06,1.6,.06,wood,2)
            orb(0,2.4,z,.14,glow,2,true)
    for i in 5:orb(-16+i*8,9,-44,7.,"b0704a",1)
func mushrooms():
    box(0,-.15,-14,60,.3,80,"4a5a3a",0)
    for j in 11:
        var z=8-j*4.4
        for sd in [-1,1]:
            var x=sd*rand(3.,6.)
            var h=rand(2.,4.5)
            cone(x,h*.5,z,.35,h,.28,"d8cfb8",1,false,14)
            var cap=orb(x,h,z,rand(1.3,2.2),["b8453a","c97a3a","8a5aa0"][(j+(1 if sd>0 else 0))%3],1)
            cap.scale=Vector3(1.,.45,1.)
            for q in 3:orb(sd*rand(1.4,3.),.15,z+rand(-2.,2.),rand(.18,.4),"6f6a55",2)
            if rng.randf()<.5:
                cone(sd*rand(1.4,2.4),.3,z+rand(-1.,1.),.1,.6,.08,"e0d6c0",2,false,10)
                var c2=orb(sd*rand(1.4,2.4),.6,z+rand(-1.,1.),.35,"d8a040",2)
                c2.scale=Vector3(1.,.5,1.)
        if j%2==0:orb(rand(-1.,1.),.9,z,.13,glow,2,true)
    for i in 6:orb(-20+i*8,6,-46,6.,"3e4a32",1)
func temple():
    box(0,-.15,-14,30,.3,70,"b0a48c",0)
    for j in 4:box(0,.15+j*.3,-28-j*1.2,12-j*1.5,.3,1.2,stone,1)
    for j in 9:
        var z=7-j*4.
        for sd in [-1,1]:
            cone(sd*4.,2.2,z,.42,4.4,.36,stone,1,false,16)
            box(sd*4.,4.55,z,1.,.3,1.,trim,1)
            box(sd*4.,.15,z,1.1,.3,1.1,trim,1)
            if j%3==1:
                box(sd*2.6,.5,z+1.5,.8,1.,.8,stone,2)
                orb(sd*2.6,1.45,z+1.5,.45,"c9b48a",2)
            if rng.randf()<.4:orb(sd*rand(1.,2.5),.2,z+rand(-1.,1.),rand(.2,.35),"8a7a5a",2)
        if j%2==0:
            cone(0,.5,z,.35,1.,.45,"7a6a50",2,false,12)
            orb(0,1.15,z,.16,glow,2,true)
    orb(0,7.,-38,4.,trim,1)
    box(0,3.,-38,9.,6.,4.,stone,1)
func icecave():
    box(0,-.15,-14,40,.3,80,"b8c8d4",0)
    box(0,8.6,-14,40,.3,80,"8aa0b4",0)
    for j in 11:
        var z=8-j*4.3
        for sd in [-1,1]:
            var x=sd*rand(4.,6.5)
            orb(x,rand(1.,2.5),z,rand(1.6,2.8),stone,1)
            orb(sd*rand(7.,9.),rand(3.5,6.),z+rand(-1.,1.),rand(2.,3.),trim,1)
            if rng.randf()<.7:cone(sd*rand(1.,4.),7.6,z+rand(-1.5,1.5),.04,1.8,.3,"d8e8f0",1,false,8)
            if rng.randf()<.5:cone(sd*rand(1.6,3.),.5,z+rand(-1.,1.),.35,1.,.05,"9fd0e8",2,false,6)
            if rng.randf()<.4:orb(sd*rand(1.5,3.),.2,z+rand(-1.5,1.5),rand(.2,.45),"a8b8c4",2)
        if j%3==1:crate(rand(-1.,1.),z,.8)
        if j%2==0:orb(rand(-1.5,1.5),.6,z,.15,glow,2,true)
    for i in 5:orb(-16+i*8,6,-44,6.,"7f97ab",1)
func coast():
    box(0,-.15,-14,60,.3,80,"c9b48a",0)
    box(-20,-.03,-14,24,.2,80,"3f6f8a",0)
    for j in 11:
        var z=8-j*4.4
        var x=-rand(4.,7.)
        orb(x,rand(.5,1.5),z,rand(1.2,2.4),stone,1)
        if rng.randf()<.5:orb(x-2.,rand(.3,1.),z+rand(-1.5,1.5),rand(.8,1.5),trim,1)
        if j%3==0:
            box(6.,1.5,z,3.,3.,3.,wood,1)
            box(6.,3.2,z,3.4,.4,3.4,trim,1)
        else:
            orb(rand(5.,7.),rand(.8,1.8),z,rand(1.5,2.5),stone,1)
        if rng.randf()<.5:orb(rand(1.5,3.),.2,z+rand(-1.,1.),rand(.2,.5),"8a8070",2)
        if rng.randf()<.4:barrel(rand(2.,3.),z+rand(-1.,1.))
        if j%2==1:
            box(-3.,.25,z,3.,.2,1.2,wood,2)
            lightpost(2.6,z,2.2)
    cone(-14,6,-40,1.6,12,1.,"e0d8c8",1,false,14)
    orb(-14,12.6,-40,.6,glow,2,true)
func salt_flat():
    box(0,-.16,-14,72,.3,80,"e2dfd5",0)
    # Thin polygonal salt crust and pale ridges on the horizon.
    for j in 85:
        cone(rand(-12.,12.),-.025,rand(-36.,7.),rand(.35,1.85),rand(.04,.09),rand(.4,1.4),"edeae1",0,false,6)
    for j in 12:
        cone(-33+j*6.,1.,rand(-44.,-37.),7.,rand(3.,7.),2.,trim,1,false,9)
    for j in 10:
        var z=7.-j*4.4
        for sd in [-1,1]:
            var x=sd*rand(3.5,6.3)
            var h=rand(1.1,4.8)
            box(x,.19,z,1.48,.38,1.48,trim,1)
            cone(x,.38+h*.5,z,.52,h,.44,stone,1,false,10)
            if h>3.6:
                box(x,h+.54,z,1.37,.32,1.37,trim,1)
            else:
                var drum=cone(x+sd*.8,.44,z+1.2,.46,1.4,.44,stone,1,false,10)
                drum.rotation.z+=PI*.5
            if (j+sd)%3!=0:
                for b in 3:
                    box(x+sd*.55,.32,z-.9-b*.94,.72,rand(.55,1.05),.92,stone,1)
            cone(sd*rand(6.,11.),.48,z,rand(1.6,3.4),rand(1.2,2.7),.32,"f1ede0",1,false,8)
            var px=sd*rand(1.9,3.1)
            var ph=rand(.55,1.55)
            box(px,ph*.5,z+.7,.22,ph,.22,wood if j%2 else stone,2)
            box(px,ph-.16,z+.7,.29,.13,.29,trim,2)
            cone(sd*rand(1.2,2.9),.14,z-1.4,.52,.34,.14,"f6f1e5",2,false,7)

func cistern():
    # A sunken pool framed by two quays and a narrow central walkway.
    box(0,-.42,-9,21,.32,38,"203e4a",0)
    box(0,-.26,-9,3.4,.52,38,"454857",0)
    for sd in [-1,1]:
        box(sd*7.,-.26,-9,4.,.52,38,"3c4050",0)
        box(sd*9.,3.6,-9,.9,7.2,38,stone,1)
        box(sd*6.8,6.6,-9,5.,.6,38,stone,1)
    box(0,4.,-25,19,8.,1.,stone,1)
    for j in 7:
        var z=7.-j*4.8
        for sd in [-1,1]:
            var x=sd*3.4
            cone(x,1.48,z,.49,3.58,.42,stone,1,false,12)
            box(x,3.3,z,1.25,.38,1.25,trim,1)
            box(x,.08,z,1.3,.78,1.3,trim,1)
            box(sd*6.2,5.25,z,5.5,2.3,1.,stone,1)
            if j%2==1:
                lightpost(sd*1.58,z,2.15)
                # Broken amber reflection across the water.
                for k in 5:
                    box(sd*rand(2.1,2.55),-.25,z+.55+k*.31,rand(.17,.56),.03,.09,"9b7955",0)
            else:
                box(sd*3.4,.01,z-2.1,3.6,.32,1.8,trim,1)
                box(sd*3.4,.52,z-2.96,3.6,.85,.22,stone,1)
            var cx=sd*rand(1.25,1.52)
            box(cx,.32,z-1.3,.78,.64,.96,stone,2)
            box(cx,.7,z-1.3,.86,.15,1.04,trim,2)
            box(cx,.52,z-.8,.16,.25,.08,wood,2)
        for k in 13:
            var a=PI*(k+.5)/13.
            var block=box(3.4*cos(a),3.35+2.6*sin(a),z,.88,.79,1.05,trim if k==6 else stone,1)
            block.rotation.z+=atan2(2.6*cos(a),-3.4*sin(a))

func marble_court():
    box(0,-.22,-15,46,.36,58,"d3cfc5",0)
    # A tiled walk with paired colonnades, stone rails and carved urns.
    for j in 13:
        var z=8.-j*3.6
        for k in range(-2,3):
            box(k*1.92,-.06,z,1.89,.12,3.56,"ece9e0" if (j+k)%2 else "e1ded8",0)
        for side in [-1,1]:
            var x=side*4.25
            box(x,.24,z,1.58,.5,1.58,trim)
            cone(x,.62,z,.76,.26,.64,stone)
            cone(x,3.05,z,.56,4.6,.44,"f4f0e5",1,false,9)
            cone(x,5.55,z,.46,.42,.84,stone)
            box(x,5.94,z,1.68,.38,1.68,trim)
            box(x,6.48,z,1.56,.72,3.6,stone)
            box(x,1.02,z-1.8,.44,.21,2.7,trim)
            for b in 4:
                cone(x,.44,z-.85-.63*b,.17,.99,.11,stone)
            if j%2==0:
                var a=side*2.46
                box(a,.57,z-1.2,1.06,1.14,1.06,stone,2)
                box(a,1.2,z-1.2,1.29,.17,1.29,trim,2)
                cone(a,1.52,z-1.2,.23,.49,.56,wood,2)
                cone(a,1.98,z-1.2,.56,.45,.3,wood,2)
                cone(a,2.25,z-1.2,.3,.16,.48,trim,2)
    for j in 5:
        box(0,.18+j*.34,-25.-j,7.4,.36,1.08,stone)
    box(0,3.7,-31.,22.,7.4,2.,trim)

func chalk_shore():
    box(0,-.18,-16,16,.36,58,"e5dac1",0)
    box(19,-.53,-16,29,.64,58,"b7c9c7",0)
    # Cliff and talus on the left, dunes and the remains of a pier on the right.
    for j in 14:
        var z=8.-j*3.45
        var h=rand(4.3,9.8)
        var x=rand(-7.4,-5.9)
        cone(x,h*.45,z,3.65,h*1.1,2.72,stone,1,false,7)
        cone(x,h*.98,z,2.89,.6,2.78,trim,1,false,7)
        cone(x+1.6,.48,z+1.,2.45,1.86,.51,"eee5cd",1,false,8)
        cone(4.4,.05,z,2.58,rand(1.,2.5),.28,"e9ddbd",1,false,9)
        for k in 3:
            var r=rand(.23,.76)
            box(rand(-3.2,-1.93),r*.36,z+k*.82,r*1.42,r,r*1.6,trim,2)
        for k in 2:
            var px=2.45+k*2.35
            var ph=rand(1.8,3.3)
            cone(px,ph*.5,z,.26,ph,.2,wood,2,false,7)
            cone(px,ph-.3,z,.235,.18,.235,"c9b99c",2)
        if j%3!=0:
            box(3.6,1.32,z,3.,.32,.28,wood)
            box(2.65,1.14,z-1.67,.21,.35,3.6,wood)
    for j in 8:
        cone(4.+j*4.,1.,-39,5.,rand(4.,11.),2.,stone,1,false,7)

func gypsum_cut():
    box(0,-.24,-14,55,.48,62,"e1dcd6",0)
    # Stepped quarry benches interrupted by natural bridges.
    for j in 11:
        var z=7.-j*4.4
        var offset=sin(j*.87)*.6
        for side in [-1,1]:
            var edge=offset+side*rand(3.1,4.25)
            var y=0.
            for k in range(3+j%3):
                var h=rand(1.55,3.1)
                var x=edge+side*(2.42+k*1.28)
                box(x,y+h*.5,z,5.,h,4.53,stone if k%2 else trim)
                box(x,y+h,z,5.27,.19,4.58,"f2eee9")
                y+=h
            for k in 4:
                var r=rand(.42,1.33)
                cone(edge-side*.6,r*.29,z+k-.7,r*.89,r,.44*r,"e7dcd1",2,false,5)
        if j%3==1:
            for k in 9:
                var a=PI*(k+.5)/9.
                var b=box(offset+3.62*cos(a),2.3+3.35*sin(a),z,1.61,1.68,2.85,stone)
                b.rotation.z+=a-PI*.5
            box(offset,6.8,z,12.,1.23,3.12,trim)
            box(offset,7.65,z,9.,.6,2.8,stone)
    for j in 6:
        box(0,j*1.52,-32.-j*1.4,14.,1.6,3.,trim if j%2 else stone)

func iron_dock():
    box(0,-.91,-14,70,.5,60,"314952",0)
    box(-3.,-.29,-14,13,.58,54,"545960",0)
    for k in [-1,1]:
        box(k*1.38,.036,-14,.1,.07,52,metal,0)
    for j in 10:
        var z=8.-j*4.65
        box(-7.,2.74,z,5.,5.48,4.65,stone)
        box(-4.41,1.76,z,.18,3.52,3.46,"35404a")
        box(-4.3,4.46,z,.36,.54,3.57,trim)
        box(-4.3,2.8,z-2.2,.46,5.6,.3,metal)
        box(-6.5,5.65,z,6.25,.32,4.65,metal)
        cone(3.39,.03,z,.39,2.45,.36,metal)
        cone(3.39,1.13,z,.44,.18,.44,trim,2)
        crate(-2.83,z,rand(1.1,1.84))
        crate(-3.12,z-1.78,1.26)
        if j%2:barrel(2.67,z-1.)
        else:lightpost(2.94,z-1.25,2.7)
        # Lattice crane and suspended hook.
        if j%3==1:
            box(6.,-.32,z,5.4,.52,4.,stone,0)
            for side in [-1,1]:
                box(5.+side*1.28,3.22,z,.63,6.66,.84,metal)
                box(5.,3.18,z,.29,6.72,.42,trim).rotation.z+=side*.4
            box(5.,6.81,z,4.32,1.24,2.34,stone)
            box(2.15,7.94,z,11.42,.65,.84,trim)
            box(2.,8.84,z,9.2,.2,.25,metal).rotation.z+=.18
            box(-.63,5.86,z,.08,3.54,.08,metal)
            box(-.63,3.95,z,.56,.6,.51,trim,2)
        box(17.,1.92,z,6.,5.,4.55,stone)

func build(i:int):
    if is_instance_valid(stage):stage.free()
    stage=Node3D.new()
    add_child(stage)
    mats={}
    theme=i
    var sky={23:"e2e3df",24:"1e2235",25:"e6e6df",26:"e1e6e6",27:"e8e3de",28:"798a92"}
    box(0,20,-48,180,110,1,sky.get(i,"6e86a2"))
    for s in [-1,1]:box(37*s,20,-14,1,110,140,sky.get(i,"758ba3"))
    rng.seed=86650+i*137
    wob.seed=4242+i
    stone=["6b7682","776961","8c795f","536881","6a7763","444357","4b4650","c09a69","6f6a64","8a8f96","4a3f37","5a524a","8a8f7a","d6b98a","6b5f55","5a5e63","556048","6f6a62","b5734a","4a5a3a","9a8e78","a8bccb","7a756a","d4cbb8","35394b","e5dfd5","e8e6dd","ded6cb","475563"][i]
    wood=["6d5041","684134","442d24","2e405a","5b402c","512937","3a2a22","7a5332","5c4434","6b4a33","4f3826","4a3a2c","7a5636","9a7448","4a2e1e","5c4a3a","5a4630","6a4a30","6a4a32","5a4632","6a5038","5a4a3a","6a4e36","ac9776","94754c","c7bba7","b0997e","c1ae9b","825e44"][i]
    trim=["aa8561","b68654","b98950","8cadbd","977753","9c7451","6e5d4a","d1a15e","b7a27c","a8b3bc","8a6a44","b0a58e","c9c2a8","e8d2a6","a8844e","c98b2e","9a8a5a","9a8460","c98a5a","c9b8a0","c9a86a","d0e0ea","b8a888","e6deca","54586c","d1cabb","f6f3eb","eee9e4","ba793a"][i]
    match i:
        0:city()
        1:village()
        2:room()
        3:station()
        4:forest()
        5:castle()
        6:dungeon()
        7:bazaar()
        8:harbor()
        9:snowpass()
        10:mine()
        11:catacomb()
        12:greenhouse()
        13:ruins()
        14:sewer()
        15:factory()
        16:swamp()
        17:archive()
        18:canyon()
        19:mushrooms()
        20:temple()
        21:icecave()
        22:coast()
        23:salt_flat()
        24:cistern()
        25:marble_court()
        26:chalk_shore()
        27:gypsum_cut()
        28:iron_dock()
func apply_jitter():
    for tag in mats.keys():
        var b=base[tag]
        var c:Color=b[0]
        if jitter_amt>0.0 and not b[1]:
            var r=RandomNumberGenerator.new()
            r.seed=jitter_seed*7919+hash(tag)
            var f=[exp(r.randfn(0.,jitter_amt)),exp(r.randfn(0.,jitter_amt)),exp(r.randfn(0.,jitter_amt))]
            var k=exp(r.randfn(0.,jitter_amt*.6))
            c=Color(clamp(c.r*f[0]*k,0.,1.),clamp(c.g*f[1]*k,0.,1.),clamp(c.b*f[2]*k,0.,1.))
        mats[tag].set_shader_parameter("pigment",c)
func save_frame(dest:String,layer:int,tint:float):
    for m in mats.values():
        m.set_shader_parameter("mode",layer)
        m.set_shader_parameter("grade",tint)
        m.set_shader_parameter("palette",palette)
    outline.set_shader_parameter("mode",layer)
    await get_tree().process_frame
    await RenderingServer.frame_post_draw
    var pic=get_viewport().get_texture().get_image()
    if pic.save_png(dest)!=OK:get_tree().quit(4)
func _ready():
    shader=load("res://world.gdshader")
    outline=ShaderMaterial.new()
    outline.shader=load("res://outline.gdshader")
    cam=Camera3D.new()
    add_child(cam)
    cam.current=true
    cam.far=80.
    var env=Environment.new()
    env.background_mode=Environment.BG_COLOR
    env.background_color=Color.BLACK
    cam.environment=env
    var args=OS.get_cmdline_user_args()
    var folder=args[0]
    var jobs=JSON.parse_string(FileAccess.get_file_as_string(args[1]))
    var built=""
    for j in jobs:
        var w=int(j["world"])
        design=int(j.get("design",0))
        if str(w)+"_"+str(design)!=built:
            build(w)
            built=str(w)+"_"+str(design)
        var cfg=RandomNumberGenerator.new()
        cfg.seed=4375+w*121+int(j["pose"])
        var z=cfg.randf_range(-3.7,6.4)
        cam.position=Vector3(cfg.randf_range(-1.38,1.38),cfg.randf_range(1.33,3.08),z)
        cam.fov=cfg.randf_range(49.,72.)
        cam.look_at(Vector3(cfg.randf_range(-1.94,1.94),cfg.randf_range(.72,2.8),z-9.))
        var pl=j["palette"]
        palette=Vector3(float(pl[0]),float(pl[1]),float(pl[2]))
        jitter_seed=int(j.get("jseed",0))
        jitter_amt=float(j.get("jamt",0.0))
        apply_jitter()
        facet_amt=float(j.get("facet",FACET))
        set_style(int(j.get("theme",0)),int(j.get("shade",0)),int(j.get("fog",1)))
        var stem=folder.path_join(str(j["name"]))
        await save_frame(stem+"_img.png",0,float(j["grade"]))
        if not j.get("masks",true):continue
        await save_frame(stem+"_class.png",1,0.)
        await save_frame(stem+"_range.png",2,0.)
        await save_frame(stem+"_keep.png",3,0.)
    print("JOBS ",jobs.size())
    get_tree().quit()
