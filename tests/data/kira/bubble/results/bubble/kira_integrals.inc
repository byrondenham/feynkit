id bubble(0,2) =
 + bubble(0,1)*(num((d-2))*den(2*msq2))
;

id bubble(1,2) =
 + bubble(1,1)*(num(((-d+3)*s+(d-3)*msq2+(-d+3)*msq1))*den(s^2+(-2*msq2-2*msq1)*s+msq2^2+(-2*msq1)*msq2+msq1^2))
 + bubble(1,0)*(num((d-2))*den(s^2+(-2*msq2-2*msq1)*s+msq2^2+(-2*msq1)*msq2+msq1^2))
 + bubble(0,1)*(num(((d-2)*s+(-d+2)*msq2+(-d+2)*msq1))*den((2*msq2)*s^2+(-4*msq2^2+(-4*msq1)*msq2)*s+2*msq2^3+(-4*msq1)*msq2^2+(2*msq1^2)*msq2))
;

id bubble(2,-1) =
 + bubble(1,0)*(num(((d-2)*s+(-d+2)*msq2+(d)*msq1))*den(2*msq1))
;

id bubble(2,0) =
 + bubble(1,0)*(num((d-2))*den(2*msq1))
;

id bubble(2,1) =
 + bubble(1,1)*(num(((-d+3)*s+(-d+3)*msq2+(d-3)*msq1))*den(s^2+(-2*msq2-2*msq1)*s+msq2^2+(-2*msq1)*msq2+msq1^2))
 + bubble(1,0)*(num(((d-2)*s+(-d+2)*msq2+(-d+2)*msq1))*den((2*msq1)*s^2+((-4*msq1)*msq2-4*msq1^2)*s+(2*msq1)*msq2^2+(-4*msq1^2)*msq2+2*msq1^3))
 + bubble(0,1)*(num((d-2))*den(s^2+(-2*msq2-2*msq1)*s+msq2^2+(-2*msq1)*msq2+msq1^2))
;
