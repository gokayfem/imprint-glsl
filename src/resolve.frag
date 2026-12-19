#version 330
uniform sampler2D winding;
out vec4 paint;
void main(){
    vec3 coverage=step(vec3(0.5),abs(texelFetch(winding,ivec2(gl_FragCoord.xy),0).rgb));
    paint=vec4(coverage,1.0);
}
