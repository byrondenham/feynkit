id triangle(-1,2,1) =
 + triangle(0,1,1)*(num(((d-2)*q3sq^2+((-d+2)*q2sq-4*msq)*q3sq+(4*msq)*q2sq))*den(2*q3sq^2+(-8*msq)*q3sq))
 + triangle(0,0,1)*(num((((d-2)*q2sq+(-2*d+4)*msq)*q3sq+((-2*d+4)*msq)*q2sq))*den((2*msq)*q3sq^2+(-8*msq^2)*q3sq))
;

id triangle(0,0,2) =
 + triangle(0,0,1)*(num((d-2))*den(2*msq))
;

id triangle(0,1,2) =
 + triangle(0,1,1)*(num((-d+3))*den(q3sq-4*msq))
 + triangle(0,0,1)*(num((d-2))*den((2*msq)*q3sq-8*msq^2))
;

id triangle(0,2,0) =
 + triangle(0,0,1)*(num((d-2))*den(2*msq))
;

id triangle(0,2,1) =
 + triangle(0,1,1)*(num((-d+3))*den(q3sq-4*msq))
 + triangle(0,0,1)*(num((d-2))*den((2*msq)*q3sq-8*msq^2))
;

id triangle(1,1,2) =
 + triangle(1,1,1)*(num(((-d+4)*q2sq))*den((2*msq)*q3sq+(-2*msq)*q2sq))
 + triangle(1,1,0)*(num(((d-3)*q2sq))*den((msq)*q3sq^2+((-2*msq)*q2sq)*q3sq+(msq)*q2sq^2))
 + triangle(0,1,1)*(num((((-d+3)*q2sq+(2*d-6)*msq)*q3sq+((2*d-6)*msq)*q2sq))*den((msq)*q3sq^3+((-2*msq)*q2sq-4*msq^2)*q3sq^2+((msq)*q2sq^2+(8*msq^2)*q2sq)*q3sq+(-4*msq^2)*q2sq^2))
 + triangle(0,0,1)*(num(((d^2-6*d+8)*q3sq+(-4*d^2+20*d-24)*msq))*den((4*msq^2)*q3sq^2+((-4*msq^2)*q2sq-16*msq^3)*q3sq+(16*msq^3)*q2sq))
;

id triangle(1,2,-1) =
 + triangle(1,1,0)*(num((((-d+2)*q2sq+4*msq)*q3sq+(d-2)*q2sq^2+(-4*msq)*q2sq))*den(2*q2sq^2+(-8*msq)*q2sq))
 + triangle(0,0,1)*(num((((d-2)*q2sq+(-2*d+4)*msq)*q3sq+((-2*d+4)*msq)*q2sq))*den((2*msq)*q2sq^2+(-8*msq^2)*q2sq))
;

id triangle(1,2,0) =
 + triangle(1,1,0)*(num((-d+3))*den(q2sq-4*msq))
 + triangle(0,0,1)*(num((d-2))*den((2*msq)*q2sq-8*msq^2))
;

id triangle(1,2,1) =
 + triangle(1,1,0)*(num((-2*d+6))*den((q2sq-4*msq)*q3sq-q2sq^2+(4*msq)*q2sq))
 + triangle(0,1,1)*(num((2*d-6))*den(q3sq^2+(-q2sq-4*msq)*q3sq+(4*msq)*q2sq))
 + triangle(0,0,1)*(num((d-2))*den(((msq)*q2sq-4*msq^2)*q3sq+(-4*msq^2)*q2sq+16*msq^3))
;

id triangle(2,1,-1) =
 + triangle(1,1,0)*(num((((-d+4)*q2sq-4*msq)*q3sq+(d-2)*q2sq^2+(-4*msq)*q2sq))*den(2*q2sq^2+(-8*msq)*q2sq))
 + triangle(0,0,1)*(num(((d-2)*q3sq+(-d+2)*q2sq))*den(q2sq^2+(-4*msq)*q2sq))
;

id triangle(2,1,0) =
 + triangle(1,1,0)*(num((-d+3))*den(q2sq-4*msq))
 + triangle(0,0,1)*(num((d-2))*den((2*msq)*q2sq-8*msq^2))
;

id triangle(2,1,1) =
 + triangle(1,1,1)*(num(((d-4)*q3sq))*den((2*msq)*q3sq+(-2*msq)*q2sq))
 + triangle(1,1,0)*(num((((-d+3)*q2sq+(2*d-6)*msq)*q3sq+((2*d-6)*msq)*q2sq))*den(((msq)*q2sq-4*msq^2)*q3sq^2+((-2*msq)*q2sq^2+(8*msq^2)*q2sq)*q3sq+(msq)*q2sq^3+(-4*msq^2)*q2sq^2))
 + triangle(0,1,1)*(num(((d-3)*q3sq))*den((msq)*q3sq^2+((-2*msq)*q2sq)*q3sq+(msq)*q2sq^2))
 + triangle(0,0,1)*(num(((-d^2+6*d-8)*q2sq+(4*d^2-20*d+24)*msq))*den(((4*msq^2)*q2sq-16*msq^3)*q3sq+(-4*msq^2)*q2sq^2+(16*msq^3)*q2sq))
;
