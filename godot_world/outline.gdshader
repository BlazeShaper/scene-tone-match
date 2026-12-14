shader_type spatial;
render_mode unshaded, cull_front;
uniform float width=0.0;
uniform vec3 ink : source_color = vec3(0.04,0.03,0.05);
uniform int mode=0;
void vertex(){
    VERTEX+=NORMAL*width;
}
void fragment(){
    if(mode!=0 || width<=0.0){
        discard;
    }
    ALBEDO=ink;
}
