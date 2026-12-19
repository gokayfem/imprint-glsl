#version 330
in vec2 point;
in vec3 layer;
flat out vec3 ink;
void main(){gl_Position=vec4(point,0.0,1.0);ink=layer;}
