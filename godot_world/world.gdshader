shader_type spatial;
render_mode unshaded, cull_disabled;
uniform vec3 pigment : source_color;
uniform bool luminous = false;
uniform int kind=1;
uniform int mode=0;
uniform float grade=0.0;
uniform int flat_shade=0;
uniform float facet=0.0;
uniform vec3 palette=vec3(1.0);
// art style controls
uniform int steps=0;
uniform float ambient=.39;
uniform vec3 mult=vec3(1.0);
uniform float sat=1.0;
uniform float contrast=1.0;
uniform float lift=0.0;
uniform vec3 lift_color=vec3(1.0);
uniform vec3 atm_cold=vec3(.16,.223,.31);
uniform vec3 atm_warm=vec3(.73,.55,.34);
uniform float fog_k=.022;
uniform vec3 glow_color=vec3(-1.0);
uniform float lw=.62;
uniform float duo=0.0;
uniform vec3 duo_dark=vec3(0.);
uniform vec3 duo_light=vec3(1.);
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
        if(flat_shade==1){
            vec3 fn=normalize(cross(dFdy(wp),dFdx(wp)));
            if(dot(fn,CAMERA_POSITION_WORLD-wp)<0.)fn=-fn;
            n=fn;
        }
        float lambert=max(0.,dot(n,normalize(vec3(.6,.82,.4))));
        float bounce=.09*clamp(wp.y,0.,2.);
        float grain=.012*sin(4.*wp.x+3.*wp.y)*sin(6.*wp.z+wp.x);
        if(steps>0){
            float raw=lambert;
            lambert=floor(lambert*float(steps)+.35)/float(steps);
            if(flat_shade==1)lambert=mix(lambert,raw,facet);
            bounce=0.;
            grain=0.;
        }
        float bands=.92+.08*smoothstep(.1,.72,lambert);
        vec3 lit=pigment*(ambient+lw*lambert+bounce+grain)*bands;
        float pl=dot(pigment,vec3(.299,.587,.114));
        lit=mix(lit,mix(duo_dark,duo_light,clamp(lambert*.8+pl*.6,0.,1.))*(.35+lw*lambert+pl*.5),duo);
        vec3 atmosphere=mix(atm_cold,atm_warm,.5+.5*grade);
        float fog=1.-exp(-fog_k*max(0.,z-3.));
        vec3 tint=vec3(1.+.36*grade,1.+.018*grade,1.-.35*grade);
        vec3 c=mix(lit*palette*tint*mult,atmosphere,fog);
        float l=dot(c,vec3(.299,.587,.114));
        c=mix(vec3(l),c,sat);
        c=mix(c,c*tint,1.-clamp(sat,0.,1.));
        c=(c-.5)*contrast+.5;
        c=mix(c,lift_color,lift);
        vec3 g=glow_color.r<0.?pigment:glow_color;
        ALBEDO=luminous?g:clamp(c,vec3(.0),vec3(1.));
    }
}
