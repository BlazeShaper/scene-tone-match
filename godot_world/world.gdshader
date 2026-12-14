shader_type spatial;
render_mode unshaded, cull_disabled;
uniform vec3 pigment : source_color;
uniform bool luminous = false;
uniform int kind=1;
uniform int mode=0;
uniform float grade=0.0;
uniform vec3 palette=vec3(1.0);
varying vec3 wp;
varying vec3 normal_world;
void vertex(){
    wp=(MODEL_MATRIX*vec4(VERTEX,1.)).xyz;
    normal_world=normalize(MODEL_NORMAL_MATRIX*NORMAL);
}
void fragment(){
    float z=-VERTEX.z;
    if(mode==1){
        ALBEDO=kind==0?vec3(1,0,0):(kind==2?vec3(0,1,0):vec3(0,0,1));
    }else if(mode==2){
        ALBEDO=z<6.?vec3(1,0,0):(z<13.?vec3(0,1,0):vec3(0,0,1));
    }else if(mode==3){
        ALBEDO=luminous?vec3(1.):vec3(0.);
    }else{
        vec3 n=normalize(normal_world);
        float lambert=max(0.,dot(n,normalize(vec3(.6,.82,.4))));
        float bands=.92+.08*smoothstep(.1,.72,lambert);
        float bounce=.09*clamp(wp.y,0.,2.);
        float grain=.012*sin(4.*wp.x+3.*wp.y)*sin(6.*wp.z+wp.x);
        vec3 lit=pigment*(.39+.62*lambert+bounce+grain)*bands;
        vec3 atmosphere=mix(vec3(.16,.223,.31),vec3(.73,.55,.34),.5+.5*grade);
        float fog=1.-exp(-.022*max(0.,z-3.));
        vec3 tint=vec3(1.+.36*grade,1.+.018*grade,1.-.35*grade);
        vec3 c=mix(lit*palette*tint,atmosphere,fog);
        ALBEDO=luminous?pigment:clamp(c,vec3(.0),vec3(1.));
    }
}
